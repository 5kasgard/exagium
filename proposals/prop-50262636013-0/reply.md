```hypothesis
Family: label-diff-linear. Anomalies (spike, level shift, frequency change) create sharp local changes in the 64-sample sinusoid windows. A linear model on raw bytes (label-linear) is dominated by the sinusoid's amplitude. Computing first and second differences suppresses the low-frequency sinusoid and highlights anomalies. A linear model on these 125 difference features (63 first + 62 second) with per-feature z-score normalization should achieve higher accuracy at similar CPU cost (just a few arithmetic ops per sample). If dev accuracy does not exceed label-linear, the hypothesis fails.
```

```python
"""label-diff-linear: linear model on first/second differences of 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weight format: magic 0x4449464C, d, H=0, C, n_feat; float32 mean[n_feat], std[n_feat], W[n_feat][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def diff_features(X):  # X: (n, 64) uint8 -> (n, 125) float32
    Xf = X.astype(np.float32)
    d1 = Xf[:, 1:] - Xf[:, :-1]           # 63
    d2 = d1[:, 1:] - d1[:, :-1]           # 62
    return np.concatenate([d1, d2], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]

    # compute all difference features
    Z_all = diff_features(X)               # (n, 125)
    feat_sets = {
        "first":  slice(0, 63),
        "second": slice(63, 125),
        "both":   slice(0, 125),
    }

    # tuning split: last 20% (file order)
    split = int(0.8 * n)
    idx_train, idx_tune = np.arange(split), np.arange(split, n)

    rng = np.random.default_rng(SEED)
    best_acc, best_name, best_W, best_b = -1, None, None, None

    for name, sl in feat_sets.items():
        Z = Z_all[:, sl]
        # normalize on training split
        mu = Z[idx_train].mean(axis=0)
        sd = Z[idx_train].std(axis=0)
        sd[sd == 0] = 1.0
        Z_norm = (Z - mu) / sd

        k = Z_norm.shape[1]
        W = np.zeros((k, C), np.float32)
        b = np.zeros(C, np.float32)
        params = [W, b]
        state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
        t = 0

        for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / split))):
            order = rng.permutation(split)
            for s in range(0, split, BATCH):
                idx = idx_train[order[s:s + BATCH]]
                z, yy = Z_norm[idx], y[idx]
                S = z @ W + b
                S -= S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                g = (P / len(yy)).astype(np.float32)
                grads = [z.T @ g + L2 * W, g.sum(0)]
                t += 1
                for i, (p, gr) in enumerate(zip(params, grads)):
                    m, v = state[i]
                    m *= 0.9; m += 0.1 * gr
                    v *= 0.999; v += 0.001 * gr * gr
                    p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

        # evaluate on tuning split
        Z_tune = Z_norm[idx_tune]
        scores = Z_tune @ W + b
        pred = scores.argmax(axis=1)
        acc = (pred == y[idx_tune]).mean()
        if acc > best_acc:
            best_acc, best_name = acc, name
            best_W, best_b = W.copy(), b.copy()
            best_mu, best_sd = mu.copy(), sd.copy()
            best_sl = sl

    # retrain on all data with best feature set
    Z = Z_all[:, best_sl]
    mu, sd = Z.mean(axis=0), Z.std(axis=0)
    sd[sd == 0] = 1.0
    Z_norm = (Z - mu) / sd
    k = Z_norm.shape[1]
    W = np.zeros((k, C), np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_norm[idx], y[idx]
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # write weights.bin
    n_feat = k
    magic = 0x4449464C  # "DIFL"
    hdr = struct.pack("<5i", magic, X.shape[1], 0, C, n_feat)
    body = (mu.astype("<f4").tobytes() +
            sd.astype("<f4").tobytes() +
            W.astype("<f4").tobytes() +
            b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(hdr + body)


if __name__ == "__main__":
    main()
```

```c
/* label-diff-linear inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weight format: magic 0x4449464C, d, H=0, C, n_feat; float32 mean[n_feat], std[n_feat], W[n_feat][C], b[C]. */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x4449464C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], n_feat = hd[4];
    if (d != 64 || H != 0 || C != 2 || n_feat != 125 && n_feat != 63 && n_feat != 62) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    long expected = 20 + 4L * n_feat * 2 + 4L * n_feat * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + n_feat;
    const float *W    = std + n_feat;
    const float *b    = W + (long)n_feat * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * n_feat);
    float *score = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // compute differences
        float prev = xi[0];
        int fidx = 0;
        // first differences (63)
        for (int j = 1; j < 64; j++) {
            float cur = xi[j];
            feat[fidx++] = cur - prev;
            prev = cur;
        }
        // second differences (62) if n_feat == 125
        if (n_feat == 125) {
            float prev_d = feat[0];
            for (int j = 1; j < 63; j++) {
                feat[fidx++] = feat[j] - prev_d;
                prev_d = feat[j];
            }
        }
        // normalize and compute scores
        for (int c = 0; c < C; c++) score[c] = b[c];
        for (int f = 0; f < n_feat; f++) {
            float val = (feat[f] - mean[f]) / std[f];
            for (int c = 0; c < C; c++) score[c] += val * W[(long)f * C + c];
        }
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```