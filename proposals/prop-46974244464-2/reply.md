```hypothesis
Family: label-fm (factorization machine with per-feature-value embeddings).
Why: Adult has 14 byte-wide features with strong pairwise interactions (e.g., education × occupation). A linear model misses these; a full FM captures all pairwise interactions in O(d·k) time/space with k=8, adding only ~130 KiB. It should beat label-linear (0.8524) and approach label-gbdt (0.8664) at a fraction of the inference cost.
Failure signal: If dev accuracy ≤ 0.8524 or instructions/item ≥ 2000, the FM is not pulling its weight.
```
```python
"""Factorization Machine family for tabular label tasks with byte features.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Weights format (little-endian):
  int32 magic=0x464D4C31, d, k, C
  for each class c in 0..C-1:
    float32 bias_c
    float32 linear_c[d][256]
    float32 emb_c[d][256][k]
Hyperparameter k (embedding dim) chosen on last 20% of train.in (tuning split).
"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
K_CHOICES = (4, 8, 16)          # tuned on the tuning split


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def fm_forward(params, X, d, k, C):
    """params: list per class of (bias, linear[d][256], emb[d][256][k])"""
    n = X.shape[0]
    logits = np.zeros((n, C), np.float32)
    for c in range(C):
        bias, linear, emb = params[c]
        logits[:, c] = bias
        # linear term
        for j in range(d):
            logits[:, c] += linear[j, X[:, j]]
        # second-order term
        for f in range(k):
            s = np.zeros(n, np.float32)
            sq = np.zeros(n, np.float32)
            for j in range(d):
                v = emb[j, X[:, j], f]
                s += v
                sq += v * v
            logits[:, c] += 0.5 * (s * s - sq)
    return logits


def fm_backward(params, X, y, d, k, C, probs):
    """Compute gradients for one minibatch. Returns list of grads per class."""
    n = X.shape[0]
    grads = []
    for c in range(C):
        bias, linear, emb = params[c]
        g = probs[:, c].copy()
        g[np.arange(n), y] -= 1.0
        g /= n
        g = g.astype(np.float32)

        dbias = g.sum()
        dlinear = np.zeros_like(linear)
        demb = np.zeros_like(emb)

        # linear gradients
        for j in range(d):
            np.add.at(dlinear[j], X[:, j], g)

        # embedding gradients
        for f in range(k):
            s = np.zeros(n, np.float32)
            for j in range(d):
                s += emb[j, X[:, j], f]
            for j in range(d):
                idx = X[:, j]
                # g_i * (s_i - v_ij)
                demb[j, idx, f] += np.bincount(idx, weights=g * (s - emb[j, idx, f]), minlength=256)

        grads.append((np.float32(dbias), dlinear.astype(np.float32), demb.astype(np.float32)))
    return grads


def train_fm(X, y, d, k, C, rng, n_epochs):
    # init params per class
    params = []
    for _ in range(C):
        bias = np.float32(0.0)
        linear = rng.normal(0, 0.01, (d, 256)).astype(np.float32)
        emb = rng.normal(0, 0.01, (d, 256, k)).astype(np.float32)
        params.append([bias, linear, emb])

    # Adam state
    state = []
    for c in range(C):
        state.append([
            (np.zeros_like(params[c][0]), np.zeros_like(params[c][0])),
            (np.zeros_like(params[c][1]), np.zeros_like(params[c][1])),
            (np.zeros_like(params[c][2]), np.zeros_like(params[c][2])),
        ])

    t = 0
    n = X.shape[0]
    for _ in range(n_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            logits = fm_forward(params, xb, d, k, C)
            logits -= logits.max(axis=1, keepdims=True)
            exp = np.exp(logits)
            probs = exp / exp.sum(axis=1, keepdims=True)
            grads = fm_backward(params, xb, yb, d, k, C, probs)

            t += 1
            for c in range(C):
                for i in range(3):
                    p = params[c][i]
                    gr = grads[c][i]
                    if i == 0:
                        gr += L2 * p
                    else:
                        gr += L2 * p
                    m, v = state[c][i]
                    m *= 0.9; m += 0.1 * gr
                    v *= 0.999; v += 0.001 * gr * gr
                    m_hat = m / (1 - 0.9 ** t)
                    v_hat = v / (1 - 0.999 ** t)
                    p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params


def eval_acc(params, X, y, d, k, C):
    logits = fm_forward(params, X, d, k, C)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]

    # tuning split: last 20% in file order
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_va, y_va = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    best_k, best_acc = K_CHOICES[0], -1.0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / max(1, len(X_tr))))

    for k in K_CHOICES:
        params = train_fm(X_tr, y_tr, d, k, C, np.random.default_rng(SEED), epochs)
        acc = eval_acc(params, X_va, y_va, d, k, C)
        if acc > best_acc:
            best_acc, best_k = acc, k

    # final training on all data
    params = train_fm(X, y, d, best_k, C, np.random.default_rng(SEED), epochs)

    # write weights.bin
    magic, hdr = 0x464D4C31, struct.pack("<4i", 0x464D4C31, d, best_k, C)
    out = bytearray(hdr)
    for c in range(C):
        bias, linear, emb = params[c]
        out += struct.pack("<f", bias)
        out += linear.astype("<f4").tobytes()
        out += emb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference for label tasks.
 * ./infer weights.bin in.rec N
 * weights.bin format (little-endian):
 *   int32 magic=0x464D4C31, d, k, C
 *   for each class c:
 *     float32 bias_c
 *     float32 linear_c[d][256]
 *     float32 emb_c[d][256][k]
 * Each input record = d bytes. Output = 1 byte (class index). */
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (d <= 0 || k <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }

    /* expected size: 16 + C * (4 + 4*d*256 + 4*d*256*k) */
    long expect = 16L + (long)C * (4L + 4L * d * 256L + 4L * d * 256L * k);
    if (nw != expect) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    /* allocate buffers */
    float *logits = (float *)malloc(C * sizeof(float));
    float *emb_sum = (float *)malloc(k * sizeof(float));
    float *emb_sq  = (float *)malloc(k * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }

        for (int c = 0; c < C; c++) {
            float bias = *p++;
            const float *linear = p; p += d * 256;
            const float *emb = p; p += d * 256 * k;

            float sum = bias;
            for (int f = 0; f < k; f++) { emb_sum[f] = 0.0f; emb_sq[f] = 0.0f; }

            for (int j = 0; j < d; j++) {
                int v = xi[j];
                sum += linear[j * 256 + v];
                const float *e = emb + (j * 256 + v) * k;
                for (int f = 0; f < k; f++) {
                    float val = e[f];
                    emb_sum[f] += val;
                    emb_sq[f]  += val * val;
                }
            }
            float second = 0.0f;
            for (int f = 0; f < k; f++) second += emb_sum[f] * emb_sum[f] - emb_sq[f];
            logits[c] = sum + 0.5f * second;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(logits); free(emb_sum); free(emb_sq);
    return 0;
}
```