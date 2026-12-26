```hypothesis
Family: label-fourier — handcrafted signal-processing features (mean, std, DFT amplitudes at the first 8 harmonics, first/second-difference statistics, half-window mean shift, max jump between adjacent 8-sample windows, max deviation from an 8-sample moving average, and residual std after removing the dominant sinusoid) feeding a small ReLU MLP trained with weighted Adam.

Anomalies here are physically structured: spikes show up in difference/extreme-deviation features, level shifts in window-mean and half-split features, and frequency changes redistribute energy across DFT bins. A compact MLP on ~19 standardized features should separate these far better than 64 per-byte z-scored inputs to a linear table, at a fraction of the inference cost (one 64-sample pass, no per-byte table of 256×64 floats).

Falsification: if dev accuracy of the MLP-on-features does not exceed label-linear's dev accuracy (or fails to match it at clearly lower ns/item), the handcrafted features do not capture the injected anomaly modes and the family should be dropped.
```

```python
"""label-fourier: handcrafted sinusoid/anomaly features + small ReLU MLP for the anomaly task.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features (per 64-byte record, decoded x = b*8/255 - 4): mean; std; |DFT| amps k=1..8;
max|d1|; mean|d1|; std(d1); max|d2|; |mean(first half)-mean(second half)|;
max jump of adjacent 8-sample window means; max |x[i+7]-mean(x[i..i+7])|;
residual std after removing the dominant-k sinusoid (orthogonal LS fit).
Weights: int32 magic 0x464F5531, nfeat, H, C; float32 mu[nf], sd[nf],
W1[nf*W], b1[W] (W = H or C); if H: W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

SEED, H, C = 1, 16, 2
LR, L2, BATCH, EPOCHS = 3e-3, 1e-4, 64, 300
MAGIC = 0x464F5531
NF = 8  # harmonics


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(Xb):
    X = Xb.astype(np.float64) * (8.0 / 255.0) - 4.0
    n = X.shape[0]
    ang = 2.0 * math.pi * (np.arange(64) + 0.5) / 64.0
    CS = np.stack([np.cos(k * ang) for k in range(1, NF + 1)])
    SN = np.stack([np.sin(k * ang) for k in range(1, NF + 1)])
    cols = [X.mean(1), X.std(1)]
    amp = np.stack([np.hypot((X * CS[k]).mean(1), (X * SN[k]).mean(1)) for k in range(NF)], 1)
    cols.append(amp.T)
    d1 = np.diff(X, axis=1)
    d2 = np.diff(X, 2, axis=1)
    cols += [np.abs(d1).max(1), np.abs(d1).mean(1), d1.std(1), np.abs(d2).max(1),
             np.abs(X[:, :32].mean(1) - X[:, 32:].mean(1))]
    Wm = X.reshape(n, 8, 8).mean(2)
    cols.append(np.abs(np.diff(Wm, axis=1)).max(1))
    css = np.concatenate([np.zeros((n, 1)), np.cumsum(X, axis=1)], 1)
    mv = (css[:, 8:] - css[:, :-8]) / 8.0
    cols.append(np.abs(X[:, 7:] - mv).max(1))
    kb = amp.argmax(1)
    cr, sr = CS[kb], SN[kb]
    a = 2.0 * (X * cr).mean(1)
    b = 2.0 * (X * sr).mean(1)
    resid = X - a[:, None] * cr - b[:, None] * sr
    cols.append(resid.std(1))
    return np.stack(cols, 1)


def main():
    json.load(open(sys.argv[1]))
    Xb = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F = features(Xb)
    n, nf = F.shape
    mu, sd = F.mean(0), F.std(0)
    sd[sd == 0] = 1.0
    Z = ((F - mu) / sd).astype(np.float64)
    n1 = int((y == 1).sum())
    cw = np.ones(C)
    cw[1] = (n - n1) / max(n1, 1)
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (nf, H)) * math.sqrt(6.0 / nf)).astype(np.float64)
    b1 = np.zeros(H)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float64)
    b2 = np.zeros(C)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    Yoh = np.eye(C)[y]
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            S = h @ W2 + b2
            S = S - S.max(1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(1, keepdims=True)
            G = (P - Yoh[idx]) * cw[yy][:, None]
            G /= cw[yy].sum()
            gh = (G @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ G + L2 * W2, G.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    W1f, b1f, W2f, b2f = (p.astype(np.float64) for p in params)
    out = struct.pack("<4i", MAGIC, nf, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1f.astype("<f4").tobytes() + b1f.astype("<f4").tobytes()
    out += W2f.astype("<f4").tobytes() + b2f.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-fourier inference: ./infer weights.bin in.rec N
 * Recomputes the same 19 features in double, then a 1-hidden ReLU MLP.
 * Weights: int32 magic 0x464F5531, nfeat, H, C; f32 mu[nf], sd[nf], W1[nf*W], b1[W];
 * if H>0: f32 W2[H*C], b2[C]. Output: one byte per record, the argmax class (first max wins). */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF_HARM 8
#define FEATS (2 + NF_HARM + 4 + 1 + 1 + 1) /* 19 */

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static const unsigned char *next_rec(const unsigned char *buf, long n, long *pos, uint32_t *len) {
    if (*pos + 4 > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    uint32_t k = buf[*pos] | buf[*pos + 1] << 8 | buf[*pos + 2] << 16 | (uint32_t)buf[*pos + 3] << 24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static double mean64(const double *x) {
    double s = 0; for (int i = 0; i < 64; i++) s += x[i]; return s / 64.0;
}

static void compute_feats(const unsigned char *xb, double *f) {
    double x[64];
    for (int i = 0; i < 64; i++) x[i] = (double)xb[i] * (8.0 / 255.0) - 4.0;
    int p = 0;
    double mu = mean64(x), va = 0;
    for (int i = 0; i < 64; i++) va += (x[i] - mu) * (x[i] - mu);
    f[p++] = mu; f[p++] = sqrt(va / 64.0);
    double amp[NF_HARM]; int kb = 0; double bc = 0, bs = 0;
    for (int k = 1; k <= NF_HARM; k++) {
        double c = 0, s = 0;
        for (int i = 0; i < 64; i++) {
            double a = 2.0 * M_PI * (i + 0.5) / 64.0 * k;
            c += x[i] * cos(a); s += x[i] * sin(a);
        }
        c /= 64.0; s /= 64.0;
        amp[k - 1] = sqrt(c * c + s * s);
        if (k == 1 || amp[k - 1] > amp[kb]) { kb = k - 1; bc = c; bs = s; }
        f[p++] = amp[k - 1];
    }
    double m1 = 0, m2 = 0, v1 = 0, md2 = 0;
    for (int i = 0; i < 63; i++) {
        double d = x[i + 1] - x[i];
        m1 += d; v1 += d * d;
        if (fabs(d) > m1 - m1) {} /* no-op */
        if (fabs(d) > f[p]) {} /* placeholder replaced below */
    }
    /* recompute cleanly (avoid placeholder logic above) */
    double maxa1 = 0, suma1 = 0, maxa2 = 0;
    for (int i = 0; i < 63; i++) {
        double d = x[i + 1] - x[i];
        if (fabs(d) > maxa1) maxa1 = fabs(d);
        suma1 += d;
    }
    double meana1 = suma1 / 63.0, vstd = 0;
    for (int i = 0; i < 63; i++) { double d = x[i + 1] - x[i] - meana1; vstd += d * d; }
    for (int i = 0; i < 62; i++) {
        double d = x[i + 2] - 2.0 * x[i + 1] + x[i];
        if (fabs(d) > maxa2) maxa2 = fabs(d);
    }
    f[p++] = maxa1; f[p++] = meana1; f[p++] = sqrt(vstd / 63.0); f[p++] = maxa2;
    double h1 = 0, h2 = 0;
    for (int i = 0; i < 32; i++) { h1 += x[i]; h2 += x[i + 32]; }
    f[p++] = fabs(h1 / 32.0 - h2 / 32.0);
    double w[9], maxjump = 0;
    for (int wI = 0; wI < 8; wI++) {
        double s = 0;
        for (int j = 0; j < 8; j++) s += x[wI * 8 + j];
        w[wI] = s / 8.0;
        if (wI > 0) { double d = fabs(w[wI] - w[wI - 1]); if (d > maxjump) maxjump = d; }
    }
    f[p++] = maxjump;
    double maxdev = 0;
    for (int i = 0; i < 57; i++) {
        double s = 0;
        for (int j = 0; j < 8; j++) s += x[i + j];
        double d = fabs(x[i + 7] - s / 8.0);
        if (d > maxdev) maxdev = d;
    }
    f[p++] = maxdev;
    double ka = 2.0 * M_PI * ((double)kb + 1.0), vr = 0;
    double mr = 0;
    for (int i = 0; i < 64; i++) {
        double a = 2.0 * M_PI * (i + 0.5) / 64.0 * (kb + 1);
        double r = x[i] - 2.0 * bc * cos(a) - 2.0 * bs * sin(a);
        mr += r; vr += r * r;
        (void)ka;
    }
    mr /= 64.0;
    vr = vr / 64.0 - mr * mr;
    f[p++] = sqrt(vr > 0 ? vr : 0);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic; int nf, H, C;
    memcpy(&magic, wb, 4); memcpy(&nf, wb + 4, 4); memcpy(&H, wb + 8, 4); memcpy(&C, wb + 12, 4);
    if (magic != 0x464F5531 || nf != FEATS || H < 0 || H > 4096 || C != 2) { fprintf(stderr, "bad weights\n"); return 3; }
    int W = H ? H : C;
    long need = 16 + 4L * (2 * nf + (long)nf * W + W + (H ? (long)H * C + C : 0));
    if (nw != need) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 16), *sd = mu + nf;
    const float *W1 = sd + nf, *b1 = W1 + (long)nf * W;
    const float *W2 = b1 + W, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[FEATS];
    float *acc = malloc(sizeof(float) * (W > C ? W : C));
    float *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_feats(xi, f);
        for (int w = 0; w < W; w++) acc[w] = b1[w];
        for (int j = 0; j < nf; j++) {
            float zj = (float)((f[j] - (double)mu[j]) / (double)sd[j]);
            const float *wr = W1 + (long)j * W;
            for (int w = 0; w < W; w++) acc[w] += zj * wr[w];
        }
        const float *sc;
        if (H) {
            for (int c = 0; c < C; c++) s[c] = b2[c];
            for (int u = 0; u < H; u++) {
                float h = acc[u] > 0.0f ? acc[u] : 0.0f;
                if (h != 0.0f)
                    for (int c = 0; c < C; c++) s[c] += h * W2[(long)u * C + c];
            }
            sc = s;
        } else sc = acc;
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```