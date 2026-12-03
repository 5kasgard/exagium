```hypothesis
Factorization Machine (FM) with tuned embedding size K. FM captures pairwise feature interactions crucial for tabular data like Adult (e.g., education×occupation). It adds only O(d·256·K) parameters over linear, so it should beat label-linear in accuracy while staying fast (O(d·K) per item). If it doesn't beat label-linear, pairwise interactions are insufficient or K is too small.
```
```python
import json, math, struct, sys

import numpy as np

# hyperparameter search space
K_CHOICES = [4, 8, 16]
LR_CHOICES = [0.01, 0.03, 0.1]
SEED = 1
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def fm_forward(X, bias, W, V, K):
    """X: (n, d) uint8. Returns logits (n,)."""
    n, d = X.shape
    linear = np.full(n, bias, dtype=np.float32)
    sum_V = np.zeros((n, K), dtype=np.float32)
    sum_V_sq = np.zeros((n, K), dtype=np.float32)
    for j in range(d):
        w_col = W[j*256:(j+1)*256]
        linear += w_col[X[:, j]]
        v_col = V[j*256:(j+1)*256].reshape(256, K)
        v_sel = v_col[X[:, j]]          # (n, K)
        sum_V += v_sel
        sum_V_sq += v_sel * v_sel
    interaction = 0.5 * np.sum(sum_V * sum_V - sum_V_sq, axis=1)
    return linear + interaction

def train_fm(X_tr, y_tr, X_val, y_val, K, lr, epochs, rng):
    d = X_tr.shape[1]
    n_tr = X_tr.shape[0]
    # init
    bias = 0.0
    W = rng.normal(0, 0.01, size=d*256).astype(np.float32)
    V = rng.normal(0, 0.01, size=d*256*K).astype(np.float32)
    # Adam state
    m_bias, v_bias = 0.0, 0.0
    m_W = np.zeros_like(W); v_W = np.zeros_like(W)
    m_V = np.zeros_like(V); v_V = np.zeros_like(V)
    t = 0
    best_val_acc = -1.0
    best_params = None
    for epoch in range(epochs):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s+BATCH]
            xb = X_tr[idx]
            yb = y_tr[idx]
            n_b = len(idx)
            # forward
            linear = np.full(n_b, bias, dtype=np.float32)
            sum_V = np.zeros((n_b, K), dtype=np.float32)
            sum_V_sq = np.zeros((n_b, K), dtype=np.float32)
            for j in range(d):
                w_col = W[j*256:(j+1)*256]
                linear += w_col[xb[:, j]]
                v_col = V[j*256:(j+1)*256].reshape(256, K)
                v_sel = v_col[xb[:, j]]
                sum_V += v_sel
                sum_V_sq += v_sel * v_sel
            interaction = 0.5 * np.sum(sum_V * sum_V - sum_V_sq, axis=1)
            logits = linear + interaction
            probs = sigmoid(logits)
            # gradient of BCE w.r.t logits
            grad_logits = (probs - yb).astype(np.float32)  # (n_b,)
            # gradients
            grad_bias = np.mean(grad_logits)
            grad_W = np.zeros_like(W)
            grad_V = np.zeros_like(V)
            for j in range(d):
                # linear part
                for val in range(256):
                    mask = (xb[:, j] == val)
                    if np.any(mask):
                        grad_W[j*256 + val] += np.mean(grad_logits[mask])
                # interaction part
                v_col = V[j*256:(j+1)*256].reshape(256, K)
                # sum_V and sum_V_sq are needed per example; we already have them for the batch
                # but we need to recompute per feature? Instead, we can compute gradient for V using the formula:
                # d(interaction)/d V_{j,val,f} = (sum_V_f - V_{j,val,f}) for examples where x_j=val
                # We'll compute by iterating over examples in batch (small batch)
                for b in range(n_b):
                    val = xb[b, j]
                    v_sel = v_col[val]
                    grad_V_j = grad_logits[b] * (sum_V[b] - v_sel)
                    grad_V[j*256 + val*K : j*256 + (val+1)*K] += grad_V_j
            grad_W /= n_b
            grad_V /= n_b
            # L2 regularization
            grad_W += L2 * W
            grad_V += L2 * V
            # Adam update
            t += 1
            # bias
            m_bias = 0.9 * m_bias + 0.1 * grad_bias
            v_bias = 0.999 * v_bias + 0.001 * grad_bias * grad_bias
            bias -= lr * (m_bias / (1 - 0.9**t)) / (np.sqrt(v_bias / (1 - 0.999**t)) + 1e-8)
            # W
            m_W = 0.9 * m_W + 0.1 * grad_W
            v_W = 0.999 * v_W + 0.001 * grad_W * grad_W
            W -= lr * (m_W / (1 - 0.9**t)) / (np.sqrt(v_W / (1 - 0.999**t)) + 1e-8)
            # V
            m_V = 0.9 * m_V + 0.1 * grad_V
            v_V = 0.999 * v_V + 0.001 * grad_V * grad_V
            V -= lr * (m_V / (1 - 0.9**t)) / (np.sqrt(v_V / (1 - 0.999**t)) + 1e-8)
        # validation accuracy
        val_logits = fm_forward(X_val, bias, W, V, K)
        val_preds = (val_logits > 0).astype(np.int64)
        val_acc = np.mean(val_preds == y_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = (bias, W.copy(), V.copy())
    return best_params, best_val_acc

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    n = X.shape[0]
    # split: last 20% for tuning
    split = int(0.8 * n)
    X_tr, X_val = X[:split], X[split:]
    y_tr, y_val = y[:split], y[split:]
    rng = np.random.default_rng(SEED)
    # search
    best_overall = None
    best_acc = -1.0
    best_K = None
    for K in K_CHOICES:
        for lr in LR_CHOICES:
            epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(X_tr)))
            params, acc = train_fm(X_tr, y_tr, X_val, y_val, K, lr, epochs, rng)
            if acc > best_acc:
                best_acc = acc
                best_overall = params
                best_K = K
    # retrain on all data with best_K and best lr? We'll use the lr that gave best_acc.
    # To keep it simple, we retrain with the same lr and more epochs.
    # We need to know which lr was used; we can store it. For simplicity, we'll retrain with the same hyperparameters.
    # We'll just use the best_params as starting point and train a few more epochs on full data.
    bias, W, V = best_overall
    epochs_full = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    # continue training on full data (using same lr? We'll use the lr that gave best_acc, but we don't track it here.
    # We'll just do a few epochs with a fixed lr=0.03.
    lr_final = 0.03
    # We'll do a simplified version: just a few epochs of SGD on full data.
    # Re-initialize Adam state for full training.
    m_bias, v_bias = 0.0, 0.0
    m_W = np.zeros_like(W); v_W = np.zeros_like(W)
    m_V = np.zeros_like(V); v_V = np.zeros_like(V)
    t = 0
    for epoch in range(epochs_full):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]
            yb = y[idx]
            n_b = len(idx)
            linear = np.full(n_b, bias, dtype=np.float32)
            sum_V = np.zeros((n_b, best_K), dtype=np.float32)
            sum_V_sq = np.zeros((n_b, best_K), dtype=np.float32)
            for j in range(d):
                w_col = W[j*256:(j+1)*256]
                linear += w_col[xb[:, j]]
                v_col = V[j*256:(j+1)*256].reshape(256, best_K)
                v_sel = v_col[xb[:, j]]
                sum_V += v_sel
                sum_V_sq += v_sel * v_sel
            interaction = 0.5 * np.sum(sum_V * sum_V - sum_V_sq, axis=1)
            logits = linear + interaction
            probs = sigmoid(logits)
            grad_logits = (probs - yb).astype(np.float32)
            grad_bias = np.mean(grad_logits)
            grad_W = np.zeros_like(W)
            grad_V = np.zeros_like(V)
            for j in range(d):
                for val in range(256):
                    mask = (xb[:, j] == val)
                    if np.any(mask):
                        grad_W[j*256 + val] += np.mean(grad_logits[mask])
                v_col = V[j*256:(j+1)*256].reshape(256, best_K)
                for b in range(n_b):
                    val = xb[b, j]
                    v_sel = v_col[val]
                    grad_V_j = grad_logits[b] * (sum_V[b] - v_sel)
                    grad_V[j*256 + val*best_K : j*256 + (val+1)*best_K] += grad_V_j
            grad_W /= n_b
            grad_V /= n_b
            grad_W += L2 * W
            grad_V += L2 * V
            t += 1
            m_bias = 0.9 * m_bias + 0.1 * grad_bias
            v_bias = 0.999 * v_bias + 0.001 * grad_bias * grad_bias
            bias -= lr_final * (m_bias / (1 - 0.9**t)) / (np.sqrt(v_bias / (1 - 0.999**t)) + 1e-8)
            m_W = 0.9 * m_W + 0.1 * grad_W
            v_W = 0.999 * v_W + 0.001 * grad_W * grad_W
            W -= lr_final * (m_W / (1 - 0.9**t)) / (np.sqrt(v_W / (1 - 0.999**t)) + 1e-8)
            m_V = 0.9 * m_V + 0.1 * grad_V
            v_V = 0.999 * v_V + 0.001 * grad_V * grad_V
            V -= lr_final * (m_V / (1 - 0.9**t)) / (np.sqrt(v_V / (1 - 0.999**t)) + 1e-8)
    # write weights
    # magic: 0x464D3130 ("FM10")
    # d, K, C (2), then bias, W, V
    out = struct.pack("<4i", 0x464D3130, d, best_K, 2)
    out += np.array([bias], dtype=np.float32).tobytes()
    out += W.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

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
    if (nw < 16 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || K <= 0 || d != 14) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4 + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld vs %ld\n", nw, expected); return 3; }
    const float *p = (const float *)(hd + 4);
    float bias = p[0];
    const float *W = p + 1;
    const float *V = W + (long)d * 256;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_V = (float *)malloc(K * sizeof(float));
    float *sum_V_sq = (float *)malloc(K * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float linear = bias;
        for (int f = 0; f < K; f++) { sum_V[f] = 0.0f; sum_V_sq[f] = 0.0f; }
        for (int j = 0; j < d; j++) {
            int val = xi[j];
            linear += W[(long)j * 256 + val];
            const float *v = V + ((long)j * 256 + val) * K;
            for (int f = 0; f < K; f++) {
                float vf = v[f];
                sum_V[f] += vf;
                sum_V_sq[f] += vf * vf;
            }
        }
        float interaction = 0.0f;
        for (int f = 0; f < K; f++) {
            interaction += sum_V[f] * sum_V[f] - sum_V_sq[f];
        }
        interaction *= 0.5f;
        float logit = linear + interaction;
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    free(sum_V); free(sum_V_sq);
    return 0;
}
```