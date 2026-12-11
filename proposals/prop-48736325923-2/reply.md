```hypothesis
Factorization Machine (degree-2) with a small latent dimension (k=8) adds pairwise feature interactions to a linear model. The Adult task has known interactions (e.g., education × occupation, marital-status × relationship) that a linear model misses. FM captures these with O(d·C·k) extra parameters and O(d·C·k) inference ops, keeping cost near label-linear. If dev accuracy ≤ 0.855, interactions are not beneficial here.
```

```python
"""Factorization Machine (degree-2) for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Encoding: each of the d input bytes indexes a per-feature lookup table.
Model: linear weights (C per feature value) + FM latent vectors (k per class per feature value).
Score_c = b_c + sum_j T_lin[j, x_j, c] + 0.5 * sum_f ( (sum_j V[j, x_j, c, f])^2 - sum_j V[j, x_j, c, f]^2 )
Trained with Adam (lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n))).
Hyperparameter k chosen on last 20% of train.in (file order), then retrained on all data.
Weights format: magic=0x464D3231, d, k, C; float32 T_lin[d,256,C], b_lin[C], V[d,256,C,k]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
K_CANDIDATES = [4, 8, 16]
TUNE_EPOCHS = 10


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def accuracy(params, X, y, d, C, k):
    T_lin, b_lin, V = params
    n = X.shape[0]
    correct = 0
    for i in range(n):
        lin = b_lin.copy()
        fm_sum = np.zeros((C, k), np.float32)
        fm_sum2 = np.zeros((C, k), np.float32)
        for j in range(d):
            v = X[i, j]
            lin += T_lin[j, v]
            fm_sum += V[j, v]
            fm_sum2 += V[j, v] * V[j, v]
        inter = 0.5 * ((fm_sum * fm_sum - fm_sum2).sum(axis=1))
        scores = lin + inter
        pred = np.argmax(scores)
        if pred == y[i]:
            correct += 1
    return correct / n


def train_fm(X, y, d, C, k, epochs, rng, lr=LR, l2=L2, batch=BATCH):
    T_lin = np.zeros((d, 256, C), np.float32)
    b_lin = np.zeros(C, np.float32)
    V = (rng.uniform(-1, 1, (d, 256, C, k)) * math.sqrt(6.0 / (256 * k))).astype(np.float32)
    params = [T_lin, b_lin, V]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    n = X.shape[0]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            x = X[idx]
            yy = y[idx]
            B = len(idx)
            # forward
            lin = b_lin + np.sum(T_lin[np.arange(d)[:, None], x.T], axis=0)  # (B, C)
            fm_v = np.sum(V[np.arange(d)[:, None], x.T], axis=0)  # (B, C, k)
            fm_v2 = np.sum(V[np.arange(d)[:, None], x.T] ** 2, axis=0)
            inter = 0.5 * np.sum(fm_v * fm_v - fm_v2, axis=2)
            scores = lin + inter
            # softmax
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            g = probs / B  # (B, C)
            # gradients
            grad_b = g.sum(axis=0)
            grad_T_lin = np.zeros_like(T_lin)
            grad_V = np.zeros_like(V)
            for j in range(d):
                v = x[:, j]
                for c in range(C):
                    np.add.at(grad_T_lin[j, :, c], v, g[:, c])
                    for f in range(k):
                        val = g[:, c] * (fm_v[:, c, f] - V[j, v, c, f])
                        np.add.at(grad_V[j, :, c, f], v, val)
            grads = [grad_T_lin + l2 * T_lin, grad_b + l2 * b_lin, grad_V + l2 * V]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return params


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_va, y_va = X[split:], y[split:]

    best_k, best_acc = 8, -1.0
    for k in K_CANDIDATES:
        rng = np.random.default_rng(SEED + k)
        params = train_fm(X_tr, y_tr, d, C, k, TUNE_EPOCHS, rng)
        acc = accuracy(params, X_va, y_va, d, C, k)
        if acc > best_acc:
            best_acc, best_k = acc, k

    rng = np.random.default_rng(SEED + best_k)
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    T_lin, b_lin, V = train_fm(X, y, d, C, best_k, epochs, rng)

    out = struct.pack("<4i", 0x464D3231, d, best_k, C)
    out += T_lin.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine (degree-2) inference: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte (class index). */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464D3231) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C < 1 || C > 256 || k < 1 || k > 64) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * C + C + (long)d * 256 * C * k);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *T_lin = (const float *)(hd + 4);
    const float *b_lin = T_lin + (long)d * 256 * C;
    const float *V = b_lin + C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *lin = malloc(sizeof(float) * C);
    float *fm_sum = malloc(sizeof(float) * C * k);
    float *fm_sum2 = malloc(sizeof(float) * C * k);
    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }
        for (int c = 0; c < C; c++) lin[c] = b_lin[c];
        for (int c = 0; c < C; c++) for (int f = 0; f < k; f++) {
            fm_sum[c * k + f] = 0.0f;
            fm_sum2[c * k + f] = 0.0f;
        }
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *tlin = T_lin + ((long)j * 256 + v) * C;
            const float *tv = V + ((long)j * 256 + v) * C * k;
            for (int c = 0; c < C; c++) {
                lin[c] += tlin[c];
                for (int f = 0; f < k; f++) {
                    float val = tv[c * k + f];
                    fm_sum[c * k + f] += val;
                    fm_sum2[c * k + f] += val * val;
                }
            }
        }
        float best_score = -1e30f; unsigned char best_class = 0;
        for (int c = 0; c < C; c++) {
            float inter = 0.0f;
            for (int f = 0; f < k; f++) {
                float s = fm_sum[c * k + f];
                inter += s * s - fm_sum2[c * k + f];
            }
            inter *= 0.5f;
            float score = lin[c] + inter;
            if (score > best_score) { best_score = score; best_class = (unsigned char)c; }
        }
        put_rec(stdout, &best_class, 1);
    }
    return 0;
}
```