```hypothesis
Family: label-anomfeat — anomaly-specific temporal features (raw, differences, window statistics) fed to a logistic regression. The 64-sample quantized sinusoids carry three anomaly types (spike, level shift, frequency change) that leave distinct signatures in local differences and windowed moments, which per-byte independent models miss. A compact 143-feature linear model should exceed label-linear's ~0.97 accuracy at similar cost. Failure: dev accuracy ≤ 0.97 or instructions/item > 2× label-linear.
```
```python
"""label-anomfeat: temporal features + logistic regression for anomaly detection.
Features: 64 raw, 63 first-diff, 8 window means, 8 window stds = 143 dims.
Train: Adam on first 80% of train.in, early-stop on last 20%, then refit on all.
Weights: magic 0x414E4F4D, n_feat, n_class, feat_mean[143], feat_std[143], W[143,2], b[2] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, MAX_EPOCHS, PATIENCE = 1, 3e-3, 1e-4, 64, 200, 10
VAL_FRAC = 0.2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract(X):  # X: (n, 64) uint8 -> (n, 143) float32
    n = X.shape[0]
    x = X.astype(np.float32)
    raw = x                                          # 64
    d1 = x[:, 1:] - x[:, :-1]                        # 63
    w = x.reshape(n, 8, 8)                           # 8 windows of 8
    wmean = w.mean(axis=2)                           # 8
    wstd = w.std(axis=2)                             # 8
    return np.concatenate([raw, d1, wmean, wstd], axis=1).astype(np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert X.shape[1] == 64 and C == 2

    feat = extract(X)
    n, d = feat.shape
    assert d == 143

    # split: first 80% train, last 20% val (file order)
    split = int(n * (1 - VAL_FRAC))
    idx = np.arange(n)
    tr_idx, val_idx = idx[:split], idx[split:]

    # normalize on train split
    mu = feat[tr_idx].mean(axis=0)
    sd = feat[tr_idx].std(axis=0) + 1e-6
    feat_n = (feat - mu) / sd

    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def sg(scores, yy):
        scores = scores - scores.max(axis=1, keepdims=True)
        P = np.exp(scores)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    best_val = -1.0
    best_W, best_b = W.copy(), b.copy()
    wait = 0
    t = 0

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(len(tr_idx))
        for s in range(0, len(tr_idx), BATCH):
            batch = tr_idx[order[s:s + BATCH]]
            z, yy = feat_n[batch], y[batch]
            g = sg(z @ W + b, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # validation accuracy
        val_scores = feat_n[val_idx] @ W + b
        val_pred = val_scores.argmax(axis=1)
        val_acc = (val_pred == y[val_idx]).mean()
        if val_acc > best_val + 1e-6:
            best_val = val_acc
            best_W, best_b = W.copy(), b.copy()
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break

    # retrain on all data for same number of steps (approx)
    # simple: run a few epochs on full data starting from best
    W, b = best_W, best_b
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in [W, b]]
    t = 0
    for epoch in range(min(5, MAX_EPOCHS)):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            batch = order[s:s + BATCH]
            z, yy = feat_n[batch], y[batch]
            g = sg(z @ W + b, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip([W, b], grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # save weights
    magic = 0x414E4F4D  # "ANOM"
    out = struct.pack("<3i", magic, d, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-anomfeat infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1). */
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
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x414E4F4D) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (d != 143 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 12L + 4L * d * 2 + 4L * d * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *feat_mean = (const float *)(hd + 3);
    const float *feat_std = feat_mean + d;
    const float *W = feat_std + d;
    const float *b = W + (long)d * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[143];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // raw (64)
        for (int j = 0; j < 64; j++) feat[j] = (float)xi[j];
        // first diff (63)
        for (int j = 0; j < 63; j++) feat[64 + j] = (float)xi[j + 1] - (float)xi[j];
        // window means (8) and stds (8)
        for (int w = 0; w < 8; w++) {
            float sum = 0.0f, sum2 = 0.0f;
            for (int j = 0; j < 8; j++) {
                float v = (float)xi[w * 8 + j];
                sum += v; sum2 += v * v;
            }
            float mean = sum / 8.0f;
            float var = sum2 / 8.0f - mean * mean;
            feat[127 + w] = mean;
            feat[135 + w] = sqrtf(var + 1e-6f);
        }

        // normalize and score
        for (int c = 0; c < 2; c++) scores[c] = b[c];
        for (int j = 0; j < 143; j++) {
            float z = (feat[j] - feat_mean[j]) / feat_std[j];
            scores[0] += z * W[(long)j * 2 + 0];
            scores[1] += z * W[(long)j * 2 + 1];
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```