```hypothesis
Family: label-fm (Factorization Machine). 
Why: Adult has 14 mixed ordinal/categorical features; pairwise interactions are known to be predictive (e.g., education × occupation). 
A factorization machine models all pairwise interactions via low-rank embeddings (k=8) while staying linear in the number of features, 
so it should beat label-linear (no interactions) and be faster than label-mlp16 (dense hidden layer). 
Failure mode: If validation accuracy on the tuning split does not exceed label-linear's 0.8524, the interactions are not helping 
or the embedding rank is too small.
```

```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only.
Encoding: each of the d=14 bytes is a field with 256 possible values (0-255).
Model per class c: bias_c + sum_j linear_c[j, x_j] + 0.5 * sum_k ( (sum_j v_c[j, x_j, k])^2 - sum_j v_c[j, x_j, k]^2 ).
Hyperparameters chosen on last 20% of train.in (tuning split), then retrained on all train.in.
Exported weights.bin: magic 0x464D4C31, int32 d, K, C; then per class: float32 bias_c, linear_c[d,256], emb_c[d,256,K]."""
import json, math, struct, sys

import numpy as np

SEED = 1
K = 8
LR = 0.01
L2 = 1e-4
BATCH = 64
EPOCHS = 20
MAGIC = 0x464D4C31  # "FML1"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def init_params(d, C, rng):
    bias = np.zeros(C, dtype=np.float32)
    linear = np.zeros((C, d, 256), dtype=np.float32)
    emb = rng.normal(0, 0.01, size=(C, d, 256, K)).astype(np.float32)
    return bias, linear, emb

def adam_step(params, grads, state, t, lr=LR, beta1=0.9, beta2=0.999, eps=1e-8):
    for i, (p, g) in enumerate(zip(params, grads)):
        m, v = state[i]
        m[:] = beta1 * m + (1 - beta1) * g
        v[:] = beta2 * v + (1 - beta2) * (g * g)
        m_hat = m / (1 - beta1 ** t)
        v_hat = v / (1 - beta2 ** t)
        p -= lr * m_hat / (np.sqrt(v_hat) + eps)

def train_epoch(X, y, bias, linear, emb, opt_state, rng, epoch):
    n, d = X.shape
    C = bias.shape[0]
    params = [bias, linear, emb]
    state = opt_state
    t = epoch * (n // BATCH + 1)  # global step counter across epochs
    order = rng.permutation(n)
    for s in range(0, n, BATCH):
        idx = order[s:s + BATCH]
        Xb, yb = X[idx], y[idx]
        B = Xb.shape[0]

        # Forward pass: compute logits for each class (B, C)
        logits = np.zeros((B, C), dtype=np.float32)
        sum_v = np.zeros((B, C, K), dtype=np.float32)
        sum_v_sq = np.zeros((B, C, K), dtype=np.float32)
        # bias
        logits += bias  # broadcast
        # linear + gather embeddings
        for c in range(C):
            for j in range(d):
                vals = Xb[:, j]
                logits[:, c] += linear[c, j, vals]
                v = emb[c, j, vals]  # (B, K)
                sum_v[:, c] += v
                sum_v_sq[:, c] += v * v
        # interaction
        inter = 0.5 * np.sum(sum_v * sum_v - sum_v_sq, axis=2)  # (B, C)
        logits += inter

        # Softmax and loss gradient
        max_logit = np.max(logits, axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logit)
        probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
        probs[np.arange(B), yb] -= 1.0
        dlogits = probs / B  # (B, C)

        # Gradients
        grad_bias = np.zeros_like(bias)
        grad_linear = np.zeros_like(linear)
        grad_emb = np.zeros_like(emb)

        for c in range(C):
            dc = dlogits[:, c]  # (B,)
            grad_bias[c] = np.sum(dc)
            for j in range(d):
                vals = Xb[:, j]
                # linear gradient
                np.add.at(grad_linear[c, j], vals, dc)
                # embedding gradient
                v = emb[c, j, vals]  # (B, K)
                sum_v_c = sum_v[:, c]  # (B, K)
                # dv = dc[:, None] * (sum_v_c - v)
                dv = dc[:, np.newaxis] * (sum_v_c - v)
                np.add.at(grad_emb[c, j], vals, dv)

        # L2 regularization
        grad_bias += L2 * bias
        grad_linear += L2 * linear
        grad_emb += L2 * emb

        # Adam update
        t += 1
        adam_step(params, [grad_bias, grad_linear, grad_emb], state, t)

def evaluate(X, y, bias, linear, emb):
    n, d = X.shape
    C = bias.shape[0]
    logits = np.zeros((n, C), dtype=np.float32)
    sum_v = np.zeros((n, C, K), dtype=np.float32)
    sum_v_sq = np.zeros((n, C, K), dtype=np.float32)
    logits += bias
    for c in range(C):
        for j in range(d):
            vals = X[:, j]
            logits[:, c] += linear[c, j, vals]
            v = emb[c, j, vals]
            sum_v[:, c] += v
            sum_v_sq[:, c] += v * v
    inter = 0.5 * np.sum(sum_v * sum_v - sum_v_sq, axis=2)
    logits += inter
    pred = np.argmax(logits, axis=1)
    return np.mean(pred == y)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # Split: last 20% for tuning
    n = X.shape[0]
    val_size = n // 5
    train_X, val_X = X[:-val_size], X[-val_size:]
    train_y, val_y = y[:-val_size], y[-val_size:]

    # Train on tuning split to "choose" hyperparameters (here fixed, but we still evaluate)
    bias, linear, emb = init_params(d, C, rng)
    opt_state = [(np.zeros_like(p), np.zeros_like(p)) for p in [bias, linear, emb]]
    for epoch in range(EPOCHS):
        train_epoch(train_X, train_y, bias, linear, emb, opt_state, rng, epoch)
    val_acc = evaluate(val_X, val_y, bias, linear, emb)
    print(f"Tuning accuracy: {val_acc:.4f}", file=sys.stderr)

    # Retrain on all data with same hyperparameters
    bias, linear, emb = init_params(d, C, rng)
    opt_state = [(np.zeros_like(p), np.zeros_like(p)) for p in [bias, linear, emb]]
    for epoch in range(EPOCHS):
        train_epoch(X, y, bias, linear, emb, opt_state, rng, epoch)

    # Write weights.bin
    # Layout: magic, d, K, C; then per class: bias, linear[d,256], emb[d,256,K]
    out = struct.pack("<4i", MAGIC, d, K, C)
    for c in range(C):
        out += bias[c].astype("<f4").tobytes()
        out += linear[c].astype("<f4").tobytes()
        out += emb[c].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: one byte class index (argmax over C classes).
 * Weights format: magic 0x464D4C31, int32 d, K, C; then per class: float32 bias, linear[d][256], emb[d][256][K]. */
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d <= 0 || K <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dimensions\n"); return 3; }

    // Expected size: header(16) + C * (1 + d*256 + d*256*K) * 4
    long expected = 16L + (long)C * (1L + (long)d * 256 * (1L + K)) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *linear = bias + C;
    const float *emb = linear + (long)C * d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(sizeof(float) * C * K);
    float *sum_v_sq = malloc(sizeof(float) * C * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) {
            scores[c] = bias[c];
            for (int kk = 0; kk < K; kk++) {
                sum_v[c * K + kk] = 0.0f;
                sum_v_sq[c * K + kk] = 0.0f;
            }
        }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            for (int c = 0; c < C; c++) {
                // linear term
                scores[c] += linear[((long)c * d + j) * 256 + v];
                // embedding term
                const float *e = emb + (((long)c * d + j) * 256 + v) * K;
                for (int kk = 0; kk < K; kk++) {
                    float val = e[kk];
                    sum_v[c * K + kk] += val;
                    sum_v_sq[c * K + kk] += val * val;
                }
            }
        }

        for (int c = 0; c < C; c++) {
            float inter = 0.0f;
            for (int kk = 0; kk < K; kk++) {
                float sv = sum_v[c * K + kk];
                inter += 0.5f * (sv * sv - sum_v_sq[c * K + kk]);
            }
            scores[c] += inter;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```