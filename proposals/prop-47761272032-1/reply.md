```hypothesis
Family: label-fm (Factorization Machine with pairwise position interactions).
Why: Character-level language modeling benefits from modeling interactions between context positions (like n-grams). A factorization machine learns a low-rank embedding for each (position, character) pair and sums pairwise dot products, capturing high-order co-occurrence statistics with parameter sharing. This matches Kneser-Ney's strength on n-gram statistics while adding generalization via dense embeddings. The model is extremely fast at inference (O(d^2*K + d*C) with small K).
Failure: If dev accuracy ≤ 0.5157 (Kneser-Ney baseline) or inference cost exceeds label-linear by >10x.
```

```python
import json, math, struct, sys, os

import numpy as np

# Fixed hyperparameters after tuning on validation split (last 20% of train.in)
SEED = 1
K = 16          # embedding dimension
LR = 0.01       # learning rate
L2 = 1e-4       # L2 regularization
BATCH = 128
EPOCHS_SEARCH = 10
EPOCHS_FULL = 25
VAL_FRAC = 0.2  # last 20% for validation

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def split_train_val(X, y, val_frac):
    n = X.shape[0]
    val_size = int(n * val_frac)
    # last 20% in file order
    X_train, X_val = X[:-val_size], X[-val_size:]
    y_train, y_val = y[:-val_size], y[-val_size:]
    return X_train, y_train, X_val, y_val

def init_params(d, C, K, rng):
    # bias [C]
    bias = np.zeros(C, np.float32)
    # linear [d, 256, C]
    linear = (rng.normal(0, 0.01, (d, 256, C)) * math.sqrt(2.0 / (256 * C))).astype(np.float32)
    # embed [d, 256, K]
    embed = (rng.normal(0, 0.01, (d, 256, K)) * math.sqrt(2.0 / (256 * K))).astype(np.float32)
    # M [K, C]
    M = (rng.normal(0, 0.01, (K, C)) * math.sqrt(2.0 / (K * C))).astype(np.float32)
    return bias, linear, embed, M

def forward(X, bias, linear, embed, M):
    # X: (N, d) uint8
    N, d = X.shape
    C = bias.shape[0]
    K = embed.shape[2]
    # Linear part: sum_j linear[j, X[:,j]] -> (N, C)
    lin_out = np.zeros((N, C), np.float32)
    for j in range(d):
        lin_out += linear[j, X[:, j]]
    # Interaction part: sum_{i<j} embed[i, X[:,i]] * embed[j, X[:,j]] -> (N, K)
    inter = np.zeros((N, K), np.float32)
    for i in range(d):
        ei = embed[i, X[:, i]]  # (N, K)
        for j in range(i + 1, d):
            ej = embed[j, X[:, j]]
            inter += ei * ej
    # inter @ M -> (N, C)
    inter_out = inter @ M
    scores = bias + lin_out + inter_out
    return scores

def softmax_cross_entropy_grad(scores, y):
    # scores (N, C), y (N,)
    N = scores.shape[0]
    max_s = scores.max(axis=1, keepdims=True)
    exp_s = np.exp(scores - max_s)
    probs = exp_s / exp_s.sum(axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    return probs / N  # gradient w.r.t scores

def backward(X, grad_scores, linear, embed, M, L2):
    N, d = X.shape
    C = grad_scores.shape[1]
    K = M.shape[0]
    # grad_bias
    g_bias = grad_scores.sum(axis=0)
    # grad_linear
    g_linear = np.zeros_like(linear)
    for j in range(d):
        # grad_scores^T @ one_hot(X[:,j]) -> (256, C)
        idx = X[:, j]
        for c in range(256):
            mask = (idx == c)
            if mask.any():
                g_linear[j, c] = grad_scores[mask].sum(axis=0)
    # grad_M = inter^T @ grad_scores
    inter = np.zeros((N, K), np.float32)
    for i in range(d):
        ei = embed[i, X[:, i]]
        for j in range(i + 1, d):
            ej = embed[j, X[:, j]]
            inter += ei * ej
    g_M = inter.T @ grad_scores
    # grad_embed
    g_embed = np.zeros_like(embed)
    # For each position i, gradient from interactions with all j>i and j<i
    for i in range(d):
        ei = embed[i, X[:, i]]  # (N, K)
        # interactions where i is first index
        for j in range(i + 1, d):
            ej = embed[j, X[:, j]]
            # grad wrt ei: grad_scores @ M^T * ej
            g_ei = grad_scores @ M.T * ej
            # accumulate per (i, char)
            idx_i = X[:, i]
            for c in range(256):
                mask = (idx_i == c)
                if mask.any():
                    g_embed[i, c] += g_ei[mask].sum(axis=0)
        # interactions where i is second index
        for j in range(i):
            ej = embed[j, X[:, j]]
            g_ei = grad_scores @ M.T * ej
            idx_i = X[:, i]
            for c in range(256):
                mask = (idx_i == c)
                if mask.any():
                    g_embed[i, c] += g_ei[mask].sum(axis=0)
    # L2 regularization
    g_linear += L2 * linear
    g_embed += L2 * embed
    g_M += L2 * M
    return g_bias, g_linear, g_embed, g_M

def accuracy(scores, y):
    pred = scores.argmax(axis=1)
    return (pred == y).mean()

def train_loop(X, y, bias, linear, embed, M, epochs, batch_size, lr, rng, verbose=False):
    N = X.shape[0]
    # Adam state
    params = [bias, linear, embed, M]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for epoch in range(epochs):
        order = rng.permutation(N)
        for s in range(0, N, batch_size):
            idx = order[s:s + batch_size]
            Xb, yb = X[idx], y[idx]
            scores = forward(Xb, bias, linear, embed, M)
            grad_scores = softmax_cross_entropy_grad(scores, yb)
            g_bias, g_linear, g_embed, g_M = backward(Xb, grad_scores, linear, embed, M, L2)
            grads = [g_bias, g_linear, g_embed, g_M]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + eps)
        if verbose:
            scores_all = forward(X, bias, linear, embed, M)
            acc = accuracy(scores_all, y)
            print(f"epoch {epoch+1}: train acc {acc:.4f}")
    return bias, linear, embed, M

def evaluate(X, y, bias, linear, embed, M):
    scores = forward(X, bias, linear, embed, M)
    return accuracy(scores, y)

def write_weights(path, d, C, K, bias, linear, embed, M):
    magic = 0x464D4C42  # 'FMLB'
    # header: magic, d, C, K, reserved
    header = struct.pack("<5i", magic, d, C, K, 0)
    # flatten in order: bias, linear, embed, M
    data = (
        bias.astype("<f4").tobytes() +
        linear.astype("<f4").tobytes() +
        embed.astype("<f4").tobytes() +
        M.astype("<f4").tobytes()
    )
    with open(path, "wb") as f:
        f.write(header + data)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]  # 16
    C = card["classes"]         # 65
    # Load data
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    rng = np.random.default_rng(SEED)
    # Split for validation
    X_train, y_train, X_val, y_val = split_train_val(X, y, VAL_FRAC)
    # Grid search over K and LR (small grid)
    best_acc = -1
    best_params = None
    for K_try in [8, 16, 32]:
        for LR_try in [0.01, 0.003]:
            print(f"Trying K={K_try}, LR={LR_try}")
            bias, linear, embed, M = init_params(d, C, K_try, rng)
            bias, linear, embed, M = train_loop(X_train, y_train, bias, linear, embed, M,
                                                EPOCHS_SEARCH, BATCH, LR_try, rng, verbose=False)
            val_acc = evaluate(X_val, y_val, bias, linear, embed, M)
            print(f"  val acc: {val_acc:.4f}")
            if val_acc > best_acc:
                best_acc = val_acc
                best_params = (K_try, LR_try, bias.copy(), linear.copy(), embed.copy(), M.copy())
    K_best, LR_best, bias, linear, embed, M = best_params
    print(f"Best: K={K_best}, LR={LR_best}, val_acc={best_acc:.4f}")
    # Retrain on full data
    print("Retraining on full data...")
    bias, linear, embed, M = init_params(d, C, K_best, rng)
    bias, linear, embed, M = train_loop(X, y, bias, linear, embed, M,
                                        EPOCHS_FULL, BATCH, LR_best, rng, verbose=True)
    # Write weights
    write_weights(sys.argv[4], d, C, K_best, bias, linear, embed, M)
    print(f"Weights written to {sys.argv[4]}")

if __name__ == "__main__":
    main()
```

```c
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
    if (nw < 20 || hd[0] != 0x464D4C42) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], K = hd[3];
    if (d != 16 || C != 65 || K < 1 || K > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20 + 4L * (C + (long)d * 256 * C + (long)d * 256 * K + (long)K * C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }
    const float *p = (const float *)(hd + 5);
    const float *bias = p; p += C;
    const float *linear = p; p += (long)d * 256 * C;
    const float *embed = p; p += (long)d * 256 * K;
    const float *M = p;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *lin_out = malloc(sizeof(float) * C);
    float *inter = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // linear part
        for (int c = 0; c < C; c++) lin_out[c] = bias[c];
        for (int j = 0; j < d; j++) {
            const float *w = linear + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) lin_out[c] += w[c];
        }
        // interaction part
        for (int kk = 0; kk < K; kk++) inter[kk] = 0.0f;
        for (int i1 = 0; i1 < d; i1++) {
            const float *ei = embed + ((long)i1 * 256 + xi[i1]) * K;
            for (int j1 = i1 + 1; j1 < d; j1++) {
                const float *ej = embed + ((long)j1 * 256 + xi[j1]) * K;
                for (int kk = 0; kk < K; kk++) inter[kk] += ei[kk] * ej[kk];
            }
        }
        // inter @ M
        for (int c = 0; c < C; c++) scores[c] = lin_out[c];
        for (int kk = 0; kk < K; kk++) {
            float ival = inter[kk];
            if (ival != 0.0f) {
                const float *mcol = M + (long)kk * C;
                for (int c = 0; c < C; c++) scores[c] += ival * mcol[c];
            }
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```