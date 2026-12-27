```hypothesis
Family: label-shapemlp — a small ReLU MLP (one hidden layer, H=24) over deterministic hand-crafted temporal-shape features of the 64-byte window: the dequantized samples themselves, first differences (spikes give one huge |diff|; level shifts give a persistent one-sided diff), and rolling mean and rolling std over a centered width-8 window (level shifts move the local mean, frequency changes raise local std). Features are z-scored with training statistics; loss is cross-entropy with class-balanced sample weights (positives are only ~9.5%, and the metric is accuracy, so balancing prevents majority collapse). The model is stored as plain float32 weights; infer.c recomputes the same features in double and does one forward pass (~6k multiply-adds/item, far below the 100k+ of feat-mlp, near linear-table cost).
Why it should do well: all three injected anomaly types have direct, nearly threshold-separable signatures in these features, so a linear/one-hidden-layer model on them should beat the raw-byte linear table (0.9595) and approach the 0.98 feature-MLP results at much lower cost. If dev accuracy is not above label-linear's 0.9595 (or not below ~50k instr/item at matched accuracy), the hypothesis fails.
```
```python
"""label-shapemlp: class-balanced ReLU MLP over temporal-shape features for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 7, single thread)
Features per 64-sample window: dequantized value v, first difference v[i+1]-v[i], rolling mean and rolling
std over indices [i-3, i+4) (edges clipped). F = 4*d - 1. One hidden layer (Adam, L2, minibatch 64, 100 epochs).
weights.bin: int32 magic 0x41464D31, F, H, C; float32 mu[F], sd[F], W1[F*H], b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

SEED, H, LR, L2, BATCH, EPOCHS = 7, 24, 3e-3, 1e-4, 64, 100
MAGIC = 0x41464D31


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    v = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n, d = X.shape
    d1 = v[:, 1:] - v[:, :-1]
    c1 = np.zeros((n, d + 1)); c1[:, 1:] = np.cumsum(v, axis=1)
    c2 = np.zeros((n, d + 1)); c2[:, 1:] = np.cumsum(v * v, axis=1)
    idx = np.arange(d)
    lo = np.maximum(0, idx - 3)
    hi = np.minimum(d, idx + 4)
    cnt = (hi - lo).astype(np.float64)
    m = (c1[:, hi] - c1[:, lo]) / cnt
    var = (c2[:, hi] - c2[:, lo]) / cnt - m * m
    sd = np.sqrt(np.maximum(var, 0.0))
    return np.concatenate([v, d1, m, sd], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    F = 4 * d - 1
    Fc = features(X)
    mu = Fc.mean(0)
    sd = Fc.std(0)
    sd[sd == 0] = 1.0
    Z = ((Fc - mu) / sd).astype(np.float32)
    counts = np.bincount(y, minlength=C).astype(np.float64)
    wc = (len(y) / (C * np.maximum(counts, 1.0))).astype(np.float32)
    ws = wc[y]
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    n = len(y)
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy, ww = Z[idx], y[idx], ws[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            S = h @ W2 + b2
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P * ww[:, None]).astype(np.float32)
            g /= ww.sum()
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m_, v_ = state[i]
                m_ *= 0.9; m_ += 0.1 * gr
                v_ *= 0.999; v_ += 0.001 * gr * gr
                p -= LR * (m_ / (1 - 0.9 ** t)) / (np.sqrt(v_ / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, F, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += params[0].astype("<f4").tobytes() + params[1].astype("<f4").tobytes()
    out += params[2].astype("<f4").tobytes() + params[3].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-shapemlp: ./infer weights.bin in.rec N
 * Recomputes the train.py features (value, first diff, rolling mean/std over [i-3,i+4)) in double,
 * z-scores them, runs one hidden ReLU layer, outputs the argmax class byte (first max wins). */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAGIC 0x41464D31

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (!b) { fprintf(stderr, "oom\n"); exit(3); }
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static const unsigned char *next_rec(const unsigned char *buf, long n, long *pos, uint32_t *len) {
    if (!buf || *pos + 4 > n) { fprintf(stderr, "truncated input\n"); exit(3); }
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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t hd[4]; memcpy(hd, wb, 16);
    if (hd[0] != MAGIC) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (F != 255 || C != 2 || H < 1 || H > 4096) { fprintf(stderr, "bad weights header\n"); return 3; }
    long need = 16 + 4L * (F + F + (long)F * H + H + (long)H * C + C);
    if (nw != need) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 16);
    const float *sd = mu + F;
    const float *W1 = sd + F;
    const float *b1 = W1 + (long)F * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * F);
    float *h = malloc(sizeof(float) * H);
    float *sc = malloc(sizeof(float) * C);
    if (!z || !h || !sc) { fprintf(stderr, "oom\n"); return 3; }
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *r = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        double v[64], c1[65], c2[65], feat[255];
        c1[0] = 0.0; c2[0] = 0.0;
        for (int j = 0; j < 64; j++) {
            v[j] = (double)r[j] * (8.0 / 255.0) - 4.0;
            c1[j + 1] = c1[j] + v[j];
            c2[j + 1] = c2[j] + v[j] * v[j];
        }
        for (int j = 0; j < 64; j++) {
            int lo = j >= 3 ? j - 3 : 0;
            int hi = j + 4 < 64 ? j + 4 : 64;
            double cnt = (double)(hi - lo);
            double m = (c1[hi] - c1[lo]) / cnt;
            double var = (c2[hi] - c2[lo]) / cnt - m * m;
            if (var < 0.0) var = 0.0;
            feat[j] = v[j];
            if (j < 63) feat[64 + j] = v[j + 1] - v[j];
            feat[127 + j] = m;
            feat[191 + j] = sqrt(var);
        }
        for (int f = 0; f < F; f++)
            z[f] = (float)(((float)feat[f] - mu[f]) / sd[f]);
        for (int u = 0; u < H; u++) {
            double a = b1[u];
            for (int f = 0; f < F; f++) a += (double)z[f] * W1[(long)f * H + u];
            h[u] = a > 0.0 ? (float)a : 0.0f;
        }
        for (int c = 0; c < C; c++) {
            double a = b2[c];
            for (int u = 0; u < H; u++) a += (double)h[u] * W2[(long)u * C + c];
            sc[c] = (float)a;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```