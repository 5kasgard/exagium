```hypothesis
Family: anofeat-mlp — hand-crafted time-series anomaly features (raw normalized samples, first
differences, second differences, and a local z-score over a centered 7-sample window) feeding a
small ReLU MLP (256 -> 24 -> 2) trained with Adam, with the decision threshold tuned on the card's
tuning split (last 20% of train.in) and baked into the weights file.
Why: anomalies are local (spikes, level shifts, frequency changes), so local z-scores and
differences separate them sharply; a shallow MLP on these 256 features should beat raw-pixel
label-linear (~0.96) and approach the anofeat/featmlp frontier (~0.98) at ~10-15k instructions per
item, well below feat-mlp's 493k. A negative result would be dev accuracy at or below label-linear
(~0.96) or cost above ~50k instr/item, showing the features don't generalize from the tuning split.
Risks guarded against: exact same feature math (double) in numpy and C, float32 MLP in both,
fixed seed, byte-identical weights, strict weights-size validation in infer.c.
```

```python
"""anofeat-mlp: hand-crafted anomaly features + small MLP for the 64-byte anomaly task.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Features per window (256 floats, all computed in double, cast to float32 before the MLP):
  raw samples z-mapped to [-1,1] (64), first differences (64, left-zero-padded),
  second differences (64, left-zero-padded), local z-score over centered 7-sample window (64).
MLP: 256 -> H=24 ReLU -> 2 logits, Adam lr 3e-3, L2 1e-4, batch 64. The logit-difference decision
threshold is tuned for accuracy on the tuning split (last 20% of train.in, file order), then the
final model is trained on all of train. Weights file: int32 magic 0x314D4641, d=64, H, then
float32 W1[H][256], b1[H], W2[2][H], b2[2], threshold."""
import json, math, struct, sys

import numpy as np

H = 24
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 400000, 200
D = 64


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(B):
    X = (B.astype(np.float64) - 127.5) / 127.5
    n = X.shape[0]
    d1 = np.zeros((n, D))
    d1[:, 1:] = X[:, 1:] - X[:, :-1]
    d2 = np.zeros((n, D))
    d2[:, 2:] = X[:, 2:] - 2.0 * X[:, 1:-1] + X[:, :-2]
    lz = np.zeros((n, D))
    for i in range(D):
        lo, hi = max(0, i - 3), min(D, i + 4)
        w = X[:, lo:hi]
        lz[:, i] = (X[:, i] - w.mean(axis=1)) / (w.std(axis=1) + 1e-6)
    return np.concatenate([X, d1, d2, lz], axis=1)


def train_mlp(Z, y):
    n, k = Z.shape
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (2, H)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(2, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s0 in range(0, n, BATCH):
            idx = order[s0:s0 + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W1 + b1
            h = np.maximum(S, 0)
            L = h @ W2.T + b2
            L = L - L.max(axis=1, keepdims=True)
            P = np.exp(L)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gh = (g @ W2) * (S > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(axis=0), g.T @ h + L2 * W2, g.sum(axis=0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return params


def score(P, Z):
    W1, b1, W2, b2 = P
    h = np.maximum(Z @ W1 + b1, 0)
    L = h @ W2.T + b2
    return (L[:, 1] - L[:, 0]).astype(np.float64)


def main():
    card = json.load(open(sys.argv[1]))
    recs_in = records(sys.argv[2])
    recs_key = records(sys.argv[3])
    assert len(recs_in) == len(recs_key)
    B = np.frombuffer(b"".join(recs_in), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in recs_key], dtype=np.int64)
    ncut = (B.shape[0] * 4) // 5
    Pa = train_mlp(features(B[:ncut]).astype(np.float32), y[:ncut])
    sa = score(Pa, features(B[ncut:]).astype(np.float32))
    ya = y[ncut:]
    ts = np.unique(sa)
    cands = np.concatenate([[ts[0] - 1e-3], (ts[:-1] + ts[1:]) / 2.0, [ts[-1] + 1e-3]])
    best_thr, best_acc = 0.0, -1.0
    for thr in cands:
        acc = float(((sa > thr).astype(np.int64) == ya).mean())
        if acc > best_acc:
            best_acc, best_thr = acc, float(thr)
    P = train_mlp(features(B).astype(np.float32), y)
    W1, b1, W2, b2 = P
    out = struct.pack("<4i", 0x314D4641, D, H, 0)
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    out += struct.pack("<f", best_thr)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* anofeat-mlp inference: ./infer weights.bin in.rec N
 * Recomputes the 256 anomaly features per 64-byte window exactly as train.py (double math),
 * casts to float, runs 256->H ReLU->2, predicts class 1 iff (logit1 - logit0) > threshold.
 * Weights: int32 magic 0x314D4641, d, H, unused; float32 W1[H][256], b1[H], W2[2][H], b2[2], thr. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (nw < 16 || wb[0] != 0x41 || wb[1] != 0x46 || wb[2] != 0x4D || wb[3] != 0x31) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t hd0, d, Hc, unused;
    memcpy(&hd0, wb, 4); memcpy(&d, wb + 4, 4); memcpy(&Hc, wb + 8, 4); memcpy(&unused, wb + 12, 4);
    (void)hd0; (void)unused;
    if (d != 64 || Hc < 1 || Hc > 4096 ||
        nw != 16 + 4L * ((long)Hc * 256 + Hc + 2L * Hc + 2 + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *W1 = (const float *)(wb + 16), *b1 = W1 + (long)Hc * 256;
    const float *W2 = b1 + Hc, *b2 = W2 + 2L * Hc;
    float thr; memcpy(&thr, b2 + 2, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float F[256], hbuf[4096];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double X[64];
        for (int j = 0; j < 64; j++) X[j] = ((double)xi[j] - 127.5) / 127.5;
        double d1[64], d2v[64], lz[64];
        d1[0] = 0.0;
        for (int j = 1; j < 64; j++) d1[j] = X[j] - X[j - 1];
        d2v[0] = d2v[1] = 0.0;
        for (int j = 2; j < 64; j++) d2v[j] = X[j] - 2.0 * X[j - 1] + X[j - 2];
        for (int j = 0; j < 64; j++) {
            int lo = j - 3 < 0 ? 0 : j - 3, hi = j + 4 > 64 ? 64 : j + 4;
            double m = 0.0;
            for (int q = lo; q < hi; q++) m += X[q];
            m /= (double)(hi - lo);
            double v = 0.0;
            for (int q = lo; q < hi; q++) { double e = X[q] - m; v += e * e; }
            v /= (double)(hi - lo);
            lz[j] = (X[j] - m) / (sqrt(v) + 1e-6);
        }
        for (int j = 0; j < 64; j++) F[j] = (float)X[j];
        for (int j = 0; j < 64; j++) F[64 + j] = (float)d1[j];
        for (int j = 0; j < 64; j++) F[128 + j] = (float)d2v[j];
        for (int j = 0; j < 64; j++) F[192 + j] = (float)lz[j];
        for (int u = 0; u < Hc; u++) {
            const float *w = W1 + (long)u * 256;
            float a = b1[u];
            for (int j = 0; j < 256; j++) a += F[j] * w[j];
            hbuf[u] = a > 0.0f ? a : 0.0f;
        }
        double s[2];
        for (int c = 0; c < 2; c++) {
            double a = b2[c];
            const float *w = W2 + (long)c * Hc;
            for (int u = 0; u < Hc; u++) a += (double)hbuf[u] * w[u];
            s[c] = a;
        }
        unsigned char out = (s[1] - s[0] > (double)thr) ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```