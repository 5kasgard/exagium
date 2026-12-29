```hypothesis
Family: statfeat-mlp — hand-built statistical/spectral features of the 64-sample window (mean, std, max |dev| for spikes, half-window mean gap for level shifts, DFT magnitudes k=1..16 + high-frequency energy ratio for frequency changes, lag-1 autocorrelation, mean |diff|), z-scored, fed to a tiny ReLU MLP, with the class-1 decision bias tuned on the card's tuning split (last 20% of train). The three injected anomaly types each map to an explicit feature, so a linear/12-unit head on them should separate classes far better than raw-byte lookup tables (label-linear), while the DFT is done from precomputed cos/sin tables stored in the weights, keeping inference at a few thousand cheap fused multiply-adds per item — below the 7860-instr spec point. Failure evidence: dev accuracy at or below label-linear, or cost per item above the existing 0.9810@7860 front.
```

```python
"""statfeat-mlp: statistical + spectral features of fixed-size byte windows -> small ReLU MLP.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features (on raw byte values, d=64): mean, std, max|dev| (spike), |mean(first half)-mean(second half)|
(level shift), |DFT_k|/std for k=1..16 and high-frequency energy ratio (frequency change), lag-1
autocorrelation, mean |first difference|. Cos/sin tables are stored in the weights so infer.c needs no
libm trig. Weights: int32 magic 0x53464531, d, nf, H, C, nk; float32 cosT[d*nk], sinT[d*nk], mu[nf],
sd[nf], W1[nf*W], b1[W], and if H: W2[H*C], b2[C] (W = H, or C for linear)."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, math, struct, sys

import numpy as np

SEED = 1
H = 12
LR, L2, BATCH, EPOCHS = 3e-3, 1e-4, 64, 60
NK, D = 16, 64
NF = 4 + NK + 3
MAGIC = 0x53464531


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(Xf, cosT, sinT, d):
    mean = Xf.mean(1)
    xc = Xf - mean[:, None]
    std = np.sqrt((xc * xc).mean(1)) + np.float32(1e-6)
    maxdev = np.abs(xc).max(1)
    h = d // 2
    shift = np.abs(Xf[:, :h].mean(1) - Xf[:, h:].mean(1))
    re = (Xf @ cosT.T) / d
    im = (Xf @ sinT.T) / d
    mag = np.sqrt(re * re + im * im) / std[:, None]
    p = mag * mag
    hf = p[:, NK // 2:].sum(1) / (p.sum(1) + np.float32(1e-9))
    lag1 = (xc[:, :-1] * xc[:, 1:]).mean(1) / (std * std)
    md = np.abs(np.diff(Xf, axis=1)).mean(1)
    return np.concatenate([mean[:, None], std[:, None], maxdev[:, None], shift[:, None],
                           mag, hf[:, None], lag1[:, None], md[:, None]], axis=1).astype(np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == D
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    Xf = X.astype(np.float32)
    t = np.arange(d, dtype=np.float64)
    ks = np.arange(1, NK + 1, dtype=np.float64)
    cosT = np.cos(2 * np.pi * np.outer(ks, t) / d).astype(np.float32)
    sinT = np.sin(2 * np.pi * np.outer(ks, t) / d).astype(np.float32)
    F = feats(Xf, cosT, sinT, d)
    mu = F.mean(0).astype(np.float32)
    sd = F.std(0).astype(np.float32) + np.float32(1e-6)
    Z = ((F - mu) / sd).astype(np.float32)
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (NF, H)) * math.sqrt(6.0 / NF)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in (W1, b1, W2, b2)]
    params = [W1, b1, W2, b2]
    tt = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]

            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)

            a = z @ W1 + b1
            hact = np.maximum(a, 0)
            g = sg(hact @ W2 + b2)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), hact.T @ g + L2 * W2, g.sum(0)]
            tt += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** tt)) / (np.sqrt(v / (1 - 0.999 ** tt)) + 1e-8)
    # tune the class-1 decision bias on the tuning split (last 20% of train.in, file order)
    nv = n // 5
    a = Z[n - nv:] @ W1 + b1
    logits = np.maximum(a, 0) @ W2 + b2
    best, bd = -1.0, 0.0
    for delta in np.linspace(-1.5, 1.5, 61, dtype=np.float32):
        pred = (logits[:, 1] + delta > logits[:, 0]).astype(np.int64)
        acc = float((pred == y[n - nv:]).mean())
        if acc > best:
            best, bd = acc, float(delta)
    b1[1] += np.float32(bd)
    out = struct.pack("<6i", MAGIC, d, NF, H, C, NK)
    out += cosT.astype("<f4").tobytes() + sinT.astype("<f4").tobytes()
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* statfeat-mlp inference: ./infer weights.bin in.rec N
 * Recomputes the statistical/spectral features from the raw bytes using the cos/sin tables stored in
 * the weights, then runs the MLP and writes one byte (argmax class, first max wins) per record.
 * Format: int32 magic 0x53464531, d, nf, H, C, nk; float32 cosT[d*nk], sinT[d*nk], mu[nf], sd[nf],
 * W1[nf*W], b1[W], and if H: W2[H*C], b2[C] (W = H, or C for linear). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t mg, dd, nf, Hh, C, nk;
    if (nw < 24) { fprintf(stderr, "bad weights\n"); return 3; }
    memcpy(&mg, wb, 4); memcpy(&dd, wb + 4, 4); memcpy(&nf, wb + 8, 4);
    memcpy(&Hh, wb + 12, 4); memcpy(&C, wb + 16, 4); memcpy(&nk, wb + 20, 4);
    if (mg != 0x53464531) { fprintf(stderr, "bad weights\n"); return 3; }
    long W = Hh ? Hh : C;
    long nfl = 2L * nk * dd + 2L * nf + nf * W + W + (Hh ? (long)Hh * C + C : 0);
    if (dd < 1 || dd > 65536 || nf < 1 || nf > 65536 || nk < 1 || nk > 4096 ||
        C < 1 || C > 256 || Hh < 0 || Hh > 4096 || nw != 24 + 4L * nfl) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *fl = (const float *)(wb + 24);
    const float *cosT = fl, *sinT = cosT + (long)nk * dd, *mu = sinT + (long)nk * dd, *sd = mu + nf;
    const float *W1 = sd + nf, *b1 = W1 + (long)nf * W;
    const float *W2 = b1 + W, *b2 = W2 + (long)Hh * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xc = malloc(sizeof(float) * dd);
    float *mag = malloc(sizeof(float) * nk);
    float *f = malloc(sizeof(float) * nf);
    float *acc = malloc(sizeof(float) * W), *s = malloc(sizeof(float) * C);
    int half = dd / 2;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != dd) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, dd); return 3; }
        float mean = 0.0f;
        for (int j = 0; j < dd; j++) mean += (float)xi[j];
        mean /= (float)dd;
        float var = 0.0f, maxdev = 0.0f, lag1 = 0.0f, mdv = 0.0f;
        for (int j = 0; j < dd; j++) {
            float dv = (float)xi[j] - mean;
            xc[j] = dv;
            var += dv * dv;
            float a = dv < 0 ? -dv : dv;
            if (a > maxdev) maxdev = a;
            if (j + 1 < dd) { lag1 += dv * xc[j + 1]; }
        }
        lag1 /= (float)(dd - 1);
        var /= (float)dd;
        float st = sqrtf(var) + 1e-6f;
        for (int j = 0; j + 1 < dd; j++) mdv += fabsf((float)xi[j + 1] - (float)xi[j]);
        mdv /= (float)(dd - 1);
        float m1 = 0.0f, m2 = 0.0f;
        for (int j = 0; j < half; j++) m1 += (float)xi[j];
        for (int j = half; j < dd; j++) m2 += (float)xi[j];
        m1 /= (float)half; m2 /= (float)(dd - half);
        float shift = fabsf(m1 - m2);
        float pe = 0.0f, ph = 0.0f;
        for (int kk = 0; kk < nk; kk++) {
            float re = 0.0f, im = 0.0f;
            const float *ct = cosT + (long)kk * dd, *sn = sinT + (long)kk * dd;
            for (int j = 0; j < dd; j++) { float v = (float)xi[j]; re += v * ct[j]; im += v * sn[j]; }
            float p = sqrtf(re * re + im * im) / (float)dd / st;
            mag[kk] = p;
            p *= p; pe += p;
            if (kk >= nk / 2) ph += p;
        }
        float hf = ph / (pe + 1e-9f);
        int o = 0;
        f[o++] = mean; f[o++] = st; f[o++] = maxdev; f[o++] = shift;
        for (int kk = 0; kk < nk; kk++) f[o++] = mag[kk];
        f[o++] = hf; f[o++] = lag1 / (st * st); f[o++] = mdv;
        for (int j = 0; j < nf; j++) f[j] = (f[j] - mu[j]) / sd[j];
        for (int w = 0; w < W; w++) acc[w] = b1[w];
        for (int j = 0; j < nf; j++) {
            float z = f[j];
            const float *wr = W1 + (long)j * W;
            for (int w = 0; w < W; w++) acc[w] += z * wr[w];
        }
        const float *sc = acc;
        if (Hh) {
            for (int c = 0; c < C; c++) s[c] = b2[c];
            for (int u = 0; u < Hh; u++) {
                float h = acc[u] > 0.0f ? acc[u] : 0.0f;
                const float *wr = W2 + (long)u * C;
                for (int c = 0; c < C; c++) s[c] += h * wr[c];
            }
            sc = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```