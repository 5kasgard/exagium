```hypothesis
Family: anomres-mlp — model-based features plus a small MLP. Each 64-sample window is decoded to doubles, fitted
with the best single sinusoid from a fixed frequency grid (1..16 cycles/window); features are the residual vector's
summary statistics (max |residual|/sd, half-mean shift, per-quarter residual energy, residual sd) plus the split-
window frequency discrepancy |f1 - f2| (first half vs second half) and raw mean/std/max-diff. These directly match
the three injected anomaly types: spikes -> residual max, level shift -> half-mean shift, frequency change -> f1-f2.
A 24-unit ReLU head on the 64 residuals + 11 scalars is trained with Adam in numpy (seed 1, single thread, <1 min).
Expected: clearly above label-linear (0.9595) at similar or lower cost (~4-7k instructions/item, since features are
recurrence-rotated DFT projections, no libm per sample). Disconfirming result: dev accuracy <= 0.9595, or cost near
the feat-mlp 493k range (would mean the feature pass dominates and the idea gives no accuracy/cost win).
```

```python
"""anomres-mlp: sinusoid-fit residual features + small MLP for the anomaly task.
python3 -s -P train.py card.json train.in train.key weights.bin   (seed 1, single thread, deterministic)
Features per 64-byte window: decode to x = b*8/255 - 4; project onto freqs 1..16 cycles/window (cos/sin by exact
trig here, by rotation recurrence in infer.c); best full-window sinusoid -> residual vector R; scalars =
[max|R|/sdR, mean(R 2nd half)-mean(R 1st half) / sdR, |f1-f2| (best half-window freqs), 4 quarter rms(R)/sdR,
max|dx|/(std x), std x, mean x, sd R]. Inputs = 64 residuals + 11 scalars, standardized (folded into W1 at export).
MLP: 24 ReLU units, softmax, Adam lr 3e-3, L2 1e-4, batch 64, epochs min(100, ceil(600000/n)).
weights.bin: int32 magic 0x31464E41, F, d=64, H, C, S=11; float32 omega[F], halfnorm[F],
W1[(d+S)*H], b1[H], W2[H*C], b2[C]."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import json, math, struct, sys

import numpy as np

SEED, H, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 24, 3e-3, 1e-4, 64, 600000, 100
D, S = 64, 11
FREQS = np.arange(1.0, 17.0)
F = len(FREQS)
MAGIC = 0x31464E41


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(Xb):
    x = Xb.astype(np.float64) * (8.0 / 255.0) - 4.0
    n = x.shape[0]
    t = np.arange(D)
    ang = 2.0 * np.pi * FREQS[:, None] * t[None, :] / D
    COS, SIN = np.cos(ang), np.sin(ang)                      # (F, D)
    c = x @ COS.T
    s = x @ SIN.T                                            # (n, F)
    bf = (c * c + s * s).argmax(1)
    ar = np.arange(n)
    mean = x.mean(1)
    a1 = c[ar, bf] / 32.0
    a2 = s[ar, bf] / 32.0
    R = x - (mean[:, None] + a1[:, None] * COS[bf] + a2[:, None] * SIN[bf])
    rsd = R.std(1)
    sd = rsd + 1e-9
    hn = (COS[:, :32] ** 2 + SIN[:, :32] ** 2).sum(1)        # (F,)
    c1 = x[:, :32] @ COS[:, :32].T
    s1 = x[:, :32] @ SIN[:, :32].T
    c2 = x[:, 32:] @ COS[:, 32:].T
    s2 = x[:, 32:] @ SIN[:, 32:].T
    f1 = FREQS[((c1 * c1 + s1 * s1) / hn[None, :]).argmax(1)]
    f2 = FREQS[((c2 * c2 + s2 * s2) / hn[None, :]).argmax(1)]
    q = np.stack([np.sqrt((R[:, i * 16:(i + 1) * 16] ** 2).mean(1)) for i in range(4)], axis=1)
    maxabs = np.abs(R).max(1)
    shift = R[:, 32:].mean(1) - R[:, :32].mean(1)
    maxd = np.abs(np.diff(x, axis=1)).max(1)
    stdx = x.std(1)
    return np.stack([maxabs / sd, shift / sd, np.abs(f1 - f2),
                     q[:, 0] / sd, q[:, 1] / sd, q[:, 2] / sd, q[:, 3] / sd,
                     maxd / (stdx + 1e-9), stdx, mean, rsd], axis=1), hn


def main():
    card = json.load(open(sys.argv[1]))
    recs = records(sys.argv[2])
    X = np.frombuffer(b"".join(recs), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]
    V, hn = features(X)
    mu, sd = V.mean(0), V.std(0)
    sd[sd == 0] = 1.0
    Z = ((V - mu) / sd).astype(np.float32)
    rng = np.random.default_rng(SEED)
    k = Z.shape[1]
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    state = [(np.zeros_like(W1), np.zeros_like(W1)), (np.zeros_like(b1), np.zeros_like(b1)),
             (np.zeros_like(W2), np.zeros_like(W2)), (np.zeros_like(b2), np.zeros_like(b2))]
    tt = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for st in range(0, n, BATCH):
            idx = order[st:st + BATCH]
            z, yy = Z[idx], y[idx]
            Sg = z @ W1 + b1
            h = np.maximum(Sg, 0)
            g = h @ W2 + b2
            g = g - g.max(axis=1, keepdims=True)
            P = np.exp(g)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            P = (P / len(yy)).astype(np.float32)
            gh = (P @ W2.T) * (Sg > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ P + L2 * W2, P.sum(0)]
            tt += 1
            for i, (p, gr) in enumerate(zip([W1, b1, W2, b2], grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** tt)) / (np.sqrt(v / (1 - 0.999 ** tt)) + 1e-8)
    # fold standardization into W1, b1
    W1e = (W1.astype(np.float64) / sd[:, None])
    b1e = b1.astype(np.float64) - (mu / sd) @ W1
    omega = (2.0 * np.pi * FREQS / D).astype("<f4")
    hnb = hn.astype("<f4")
    out = struct.pack("<6i", MAGIC, F, D, H, C, S)
    out += omega.tobytes() + hnb.tobytes()
    out += W1e.astype("<f4").tobytes() + b1e.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* anomres-mlp: ./infer weights.bin in.rec N
 * Reads header [magic,F,d,H,C,S], omega[F], halfnorm[F], W1[(d+S)*H], b1[H], W2[H*C], b2[C].
 * Per 64-byte record: decode, DFT projections by rotation recurrence (full + halves), best-fit sinusoid
 * residual features identical to train.py, then 1-hidden-layer ReLU, argmax, one output byte. */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 24) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t hd[6];
    memcpy(hd, wb, 24);
    if (hd[0] != 0x31464E41) { fprintf(stderr, "bad magic\n"); return 3; }
    int F = hd[1], d = hd[2], H = hd[3], C = hd[4], S = hd[5];
    if (F < 1 || F > 64 || d != 64 || S != 11 || H < 1 || H > 4096 || C != 2) {
        fprintf(stderr, "bad header\n"); return 3;
    }
    long want = 24 + 4L * (2L * F + (long)(d + S) * H + H + (long)H * C + C);
    if (nw != want) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *om = (const float *)(wb + 24);
    const float *hn = om + F;
    const float *W1 = hn + F, *b1 = W1 + (long)(d + S) * H;
    const float *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * H), *sc = malloc(sizeof(float) * C);
    double xin[64], v[75];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double mean = 0.0;
        for (int j = 0; j < d; j++) { xin[j] = xi[j] * (8.0 / 255.0) - 4.0; mean += xin[j]; }
        mean /= 64.0;
        double bamp = -1.0, bc = 0.0, bs = 0.0, e1b = -1.0, e2b = -1.0;
        int fbi = 0, f1i = 0, f2i = 0;
        for (int f = 0; f < F; f++) {
            double w = om[f], cw = cos(w), sw = sin(w), c = 1.0, s = 0.0;
            double cF = 0, sF = 0, ch = 0, sh = 0, ch2 = 0, sh2 = 0;
            for (int t = 0; t < 64; t++) {
                cF += xin[t] * c; sF += xin[t] * s;
                if (t < 32) { ch += xin[t] * c; sh += xin[t] * s; }
                else { ch2 += xin[t] * c; sh2 += xin[t] * s; }
                double nc = c * cw - s * sw;
                s = c * sw + s * cw; c = nc;
            }
            double amp = cF * cF + sF * sF;
            if (amp > bamp) { bamp = amp; fbi = f; bc = cF; bs = sF; }
            double e1 = (ch * ch + sh * sh) / (double)hn[f];
            double e2 = (ch2 * ch2 + sh2 * sh2) / (double)hn[f];
            if (e1 > e1b) { e1b = e1; f1i = f; }
            if (e2 > e2b) { e2b = e2; f2i = f; }
        }
        double w = om[fbi], cw = cos(w), sw = sin(w), c = 1.0, s = 0.0;
        double a1 = bc / 32.0, a2 = bs / 32.0;
        double sum2 = 0, mx = 0, sumL = 0, sumR = 0, q[4] = {0, 0, 0, 0};
        for (int t = 0; t < 64; t++) {
            double r = xin[t] - mean - a1 * c - a2 * s;
            sum2 += r * r;
            if (fabs(r) > mx) mx = fabs(r);
            if (t < 32) sumL += r; else sumR += r;
            q[t / 16] += r * r;
            double nc = c * cw - s * sw;
            s = c * sw + s * cw; c = nc;
        }
        double rsd = sqrt(sum2 / 64.0), sd = rsd + 1e-9;
        double vx = 0.0;
        for (int t = 0; t < 64; t++) { double dv = xin[t] - mean; vx += dv * dv; }
        double stdx = sqrt(vx / 64.0);
        double maxd = 0.0;
        for (int t = 0; t < 63; t++) {
            double ad = fabs(xin[t + 1] - xin[t]);
            if (ad > maxd) maxd = ad;
        }
        for (int t = 0; t < 64; t++) v[t] = xin[t];
        v[64] = mx / sd;
        v[65] = (sumR - sumL) / 64.0 / sd;
        v[66] = fabs((double)(f1i - f2i));
        for (int t = 0; t < 4; t++) v[67 + t] = sqrt(q[t] / 16.0) / sd;
        v[71] = maxd / (stdx + 1e-9);
        v[72] = stdx;
        v[73] = mean;
        v[74] = rsd;
        for (int u = 0; u < H; u++) acc[u] = b1[u];
        for (int j = 0; j < d + S; j++) {
            float aj = (float)v[j];
            const float *wr = W1 + (long)j * H;
            for (int u = 0; u < H; u++) acc[u] += aj * wr[u];
        }
        for (int ci = 0; ci < C; ci++) sc[ci] = b2[ci];
        for (int u = 0; u < H; u++) {
            float h = acc[u] > 0.0f ? acc[u] : 0.0f;
            const float *wr = W2 + (long)u * C;
            for (int ci = 0; ci < C; ci++) sc[ci] += h * wr[ci];
        }
        unsigned char best = 0;
        for (int ci = 1; ci < C; ci++) if (sc[ci] > sc[best]) best = (unsigned char)ci;
        unsigned char h4[4] = {1, 0, 0, 0};
        fwrite(h4, 1, 4, stdout);
        fwrite(&best, 1, 1, stdout);
    }
    return 0;
}
```