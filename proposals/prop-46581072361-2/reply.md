```hypothesis
Family: label-factorized (low-rank factorized linear model).  
Why: The task predicts the next character from 16 bytes of context. The linear model uses a full one-hot weight matrix (16*256*65 parameters) which may overfit. A factorized model learns a small embedding (rank R) per (position, byte) and a shared output matrix, capturing similarities between bytes and reducing parameters. This often improves generalization on language tasks while keeping inference fast (only R*16 adds + R*65 mul-adds per item).  
Failure signal: If dev accuracy ≤ 0.3375 (label-linear) or inference cost exceeds label-linear by >20%, the approach does not meet the goal.
```

```python
"""Factorized linear model for label tasks with fixed-size byte inputs.
python3 -s -P train.py card.json train.in train.key weights.bin
Learns per-position per-byte embeddings of rank R and a shared output matrix.
Trains with Adam on cross-entropy, tunes R on last 20% of train.in, then retrains on all data.
Exported format: magic 0x46414354, int32 d, R, C; float32 emb[d][256][R], W[R][C], b[C]."""
import json, math, os, struct, sys

import numpy as np

# Force single-threaded BLAS
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
R_CANDIDATES = [8, 16, 32, 64]  # ranks to try on tuning split


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def init_params(d, C, R, rng):
    # Xavier initialization for embeddings and W
    emb = (rng.uniform(-1, 1, (d, 256, R)) * math.sqrt(6.0 / (256 + R))).astype(np.float32)
    W = (rng.uniform(-1, 1, (R, C)) * math.sqrt(6.0 / (R + C))).astype(np.float32)
    b = np.zeros(C, np.float32)
    return emb, W, b


def forward(emb, W, b, X):
    # X: (n, d) uint8
    n, d = X.shape
    R = emb.shape[2]
    # Sum embeddings for each position
    # We'll do a loop over positions for memory efficiency
    emb_sum = np.zeros((n, R), np.float32)
    for j in range(d):
        emb_sum += emb[j, X[:, j]]
    scores = emb_sum @ W + b
    return scores, emb_sum


def loss_grad(scores, y):
    # scores: (n, C), y: (n,) int64
    n = scores.shape[0]
    max_s = scores.max(axis=1, keepdims=True)
    exp_s = np.exp(scores - max_s)
    probs = exp_s / exp_s.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    grad_scores = probs / n
    loss = -np.log(np.maximum(probs[np.arange(n), y] + 1.0, 1e-12)).mean()  # not exactly, but we don't need loss value
    return grad_scores.astype(np.float32)


def evaluate(emb, W, b, X, y):
    scores, _ = forward(emb, W, b, X)
    pred = scores.argmax(axis=1)
    return (pred == y).mean()


def train_on_split(emb, W, b, X, y, rng, max_epochs):
    n = X.shape[0]
    C = b.shape[0]
    R = emb.shape[2]
    # Adam state
    params = [emb, W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = X[idx], y[idx]
            scores, emb_sum = forward(emb, W, b, z)
            g_scores = loss_grad(scores, yy)
            # Gradient wrt b
            g_b = g_scores.sum(axis=0)
            # Gradient wrt W: emb_sum^T @ g_scores
            g_W = emb_sum.T @ g_scores + L2 * W
            # Gradient wrt emb_sum
            g_emb_sum = g_scores @ W.T
            # Backprop to embeddings
            g_emb = np.zeros_like(emb)
            d = emb.shape[0]
            for j in range(d):
                # For each position, scatter-add g_emb_sum to g_emb[j, z[:, j]]
                np.add.at(g_emb[j], z[:, j], g_emb_sum)
            g_emb += L2 * emb
            grads = [g_emb, g_W, g_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return emb, W, b


def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X_all.shape[0]
    n_tune = n // 5
    X_train, X_tune = X_all[:n - n_tune], X_all[n - n_tune:]
    y_train, y_tune = y_all[:n - n_tune], y_all[n - n_tune:]

    best_R = R_CANDIDATES[0]
    best_acc = -1.0
    for R in R_CANDIDATES:
        rng = np.random.default_rng(SEED + R)
        emb, W, b = init_params(d, C, R, rng)
        max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / (n - n_tune)))
        emb, W, b = train_on_split(emb, W, b, X_train, y_train, rng, max_epochs)
        acc = evaluate(emb, W, b, X_tune, y_tune)
        if acc > best_acc:
            best_acc = acc
            best_R = R
    # Retrain on all data with best_R
    rng = np.random.default_rng(SEED + best_R)
    emb, W, b = init_params(d, C, best_R, rng)
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    emb, W, b = train_on_split(emb, W, b, X_all, y_all, rng, max_epochs)

    # Write weights
    magic = 0x46414354  # "FACT"
    out = struct.pack("<4i", magic, d, best_R, C)
    out += emb.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorized linear model inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d from weights). Output: one byte class index per record. */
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
    if (nw < 16 || hd[0] != 0x46414354) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], R = hd[2], C = hd[3];
    if (C < 1 || C > 256 || R < 1 || d < 1) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * R + (long)R * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 4);
    const float *W = emb + (long)d * 256 * R;
    const float *b = W + (long)R * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_sum = calloc(R, sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(emb_sum, 0, R * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * R;
            for (int r = 0; r < R; r++) emb_sum[r] += e[r];
        }
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int r = 0; r < R; r++) {
            float v = emb_sum[r];
            if (v != 0.0f) {
                const float *w = W + (long)r * C;
                for (int c = 0; c < C; c++) scores[c] += v * w[c];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    free(emb_sum); free(scores);
    return 0;
}
```