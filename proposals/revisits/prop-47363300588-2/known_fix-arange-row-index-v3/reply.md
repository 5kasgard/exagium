```hypothesis
Family: label-fm (factorization machine with shared embeddings). It captures pairwise feature interactions via low-rank embeddings, which should improve accuracy over linear models on tabular data with mixed categorical/ordinal features. Inference cost is O(d*k) with d=14, k=8, comparable to label-linear. If dev accuracy does not exceed label-linear (0.8524) or inference cost exceeds label-linear significantly, the hypothesis fails.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
# Hyperparameter grid for tuning (last 20% of train.in)
GRID = {
    'k': [4, 8, 16],
    'lr': [1e-3, 3e-3],
    'l2': [1e-4, 1e-5],
    'batch': [64, 256],
    'max_epochs': 100,
    'samples_per_epoch': 600000,
}

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def split_train_valid(X, y, valid_frac=0.2):
    n = X.shape[0]
    n_valid = int(n * valid_frac)
    n_train = n - n_valid
    return X[:n_train], y[:n_train], X[n_train:], y[n_train:]

def init_params(d, C, k, rng):
    # biases: (C,)
    # linear_weights: (C, d, 256)
    # embeddings: (d, 256, k)
    biases = np.zeros(C, np.float32)
    linear_weights = np.zeros((C, d, 256), np.float32)
    embeddings = (rng.normal(0, 0.01, (d, 256, k))).astype(np.float32)
    return biases, linear_weights, embeddings

def adam_step(params, grads, states, lr, l2, t, beta1=0.9, beta2=0.999, eps=1e-8):
    new_params = []
    new_states = []
    for p, g, (m, v) in zip(params, grads, states):
        g = g + l2 * p
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * (g * g)
        m_hat = m / (1 - beta1 ** t)
        v_hat = v / (1 - beta2 ** t)
        p = p - lr * m_hat / (np.sqrt(v_hat) + eps)
        new_params.append(p)
        new_states.append((m, v))
    return new_params, new_states

def forward_backward(X_batch, y_batch, biases, linear_weights, embeddings, C, k):
    n = X_batch.shape[0]
    d = X_batch.shape[1]
    # Embeddings for batch: (n, d, k)
    emb_batch = embeddings[np.arange(d), X_batch.T].transpose(1, 0, 2)  # (n, d, k)
    sum_v = emb_batch.sum(axis=1)  # (n, k)
    sum_v2 = (emb_batch * emb_batch).sum(axis=1)  # (n, k)
    # Linear part: (n, C)
    linear_part = np.zeros((n, C), np.float32)
    for c in range(C):
        for j in range(d):
            linear_part[:, c] += linear_weights[c, j, X_batch[:, j]]
    # Scores: (n, C)
    scores = biases + linear_part + 0.5 * ((sum_v * sum_v).sum(axis=1, keepdims=True) - sum_v2.sum(axis=1, keepdims=True))
    # Softmax
    max_scores = scores.max(axis=1, keepdims=True)
    exp_scores = np.exp(scores - max_scores)
    probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
    # Loss gradient dL/dscores = probs - one_hot(y)
    grad_scores = probs.copy()
    grad_scores[np.arange(n), y_batch] -= 1.0
    grad_scores /= n
    # Gradients for biases
    grad_biases = grad_scores.sum(axis=0)  # (C,)
    # Gradients for linear_weights
    grad_linear = np.zeros_like(linear_weights)
    for c in range(C):
        for j in range(d):
            np.add.at(grad_linear[c, j], X_batch[:, j], grad_scores[:, c])
    # Gradients for embeddings
    grad_emb = np.zeros_like(embeddings)
    # dL/dv_j = sum_c grad_scores[:, c] * (sum_v - v_j)
    # sum_v: (n, k), emb_batch: (n, d, k)
    for c in range(C):
        g = grad_scores[:, c, np.newaxis, np.newaxis]  # (n, 1, 1)
        diff = sum_v[:, np.newaxis, :] - emb_batch  # (n, d, k)
        grad_emb += (g * diff).sum(axis=0)  # (d, k)
    # Reshape grad_emb to (d, 256, k) by scattering? Actually grad_emb is already (d, k) summed over batch.
    # We need per-value gradients. We'll accumulate using np.add.at.
    grad_emb_full = np.zeros_like(embeddings)
    for j in range(d):
        np.add.at(grad_emb_full[j], X_batch[:, j], grad_emb[j])
    return grad_biases, grad_linear, grad_emb_full, probs

def evaluate(X, y, biases, linear_weights, embeddings, C):
    n = X.shape[0]
    d = X.shape[1]
    emb_batch = embeddings[np.arange(d), X.T].transpose(1, 0, 2)
    sum_v = emb_batch.sum(axis=1)
    sum_v2 = (emb_batch * emb_batch).sum(axis=1)
    linear_part = np.zeros((n, C), np.float32)
    for c in range(C):
        for j in range(d):
            linear_part[:, c] += linear_weights[c, j, X[:, j]]
    scores = biases + linear_part + 0.5 * ((sum_v * sum_v).sum(axis=1, keepdims=True) - sum_v2.sum(axis=1, keepdims=True))
    preds = scores.argmax(axis=1)
    return (preds == y).mean()

def train_model(X, y, X_val, y_val, d, C, k, lr, l2, batch, max_epochs, samples_per_epoch, rng):
    biases, linear_weights, embeddings = init_params(d, C, k, rng)
    params = [biases, linear_weights, embeddings]
    states = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    n = X.shape[0]
    epochs = min(max_epochs, math.ceil(samples_per_epoch / n))
    best_val_acc = -1.0
    best_params = None
    t = 0
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s+batch]
            X_batch = X[idx]
            y_batch = y[idx]
            grad_biases, grad_linear, grad_emb, _ = forward_backward(X_batch, y_batch, biases, linear_weights, embeddings, C, k)
            grads = [grad_biases, grad_linear, grad_emb]
            t += 1
            params, states = adam_step(params, grads, states, lr, l2, t)
            biases, linear_weights, embeddings = params
        val_acc = evaluate(X_val, y_val, biases, linear_weights, embeddings, C)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = (biases.copy(), linear_weights.copy(), embeddings.copy())
    return best_params, best_val_acc

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    # Split for tuning
    X_train, y_train, X_val, y_val = split_train_valid(X, y, 0.2)
    rng = np.random.default_rng(SEED)
    best_overall = None
    best_val = -1.0
    best_hp = None
    # Grid search
    for k in GRID['k']:
        for lr in GRID['lr']:
            for l2 in GRID['l2']:
                for batch in GRID['batch']:
                    # Use a fresh seed for each config to be deterministic
                    config_rng = np.random.default_rng(SEED + hash((k, lr, l2, batch)) % 2**32)
                    params, val_acc = train_model(X_train, y_train, X_val, y_val, d, C, k, lr, l2, batch,
                                                  GRID['max_epochs'], GRID['samples_per_epoch'], config_rng)
                    if val_acc > best_val:
                        best_val = val_acc
                        best_overall = params
                        best_hp = (k, lr, l2, batch)
    # Retrain on full train with best hyperparameters
    k, lr, l2, batch = best_hp
    final_rng = np.random.default_rng(SEED)
    final_params, _ = train_model(X, y, X_val, y_val, d, C, k, lr, l2, batch,
                                  GRID['max_epochs'], GRID['samples_per_epoch'], final_rng)
    biases, linear_weights, embeddings = final_params
    # Write weights.bin
    # Format: magic, d, k, C, biases[C], linear_weights[C][d][256], embeddings[d][256][k]
    magic = 0x464D4C31  # "FML1"
    out = struct.pack("<4i", magic, d, k, C)
    out += biases.astype("<f4").tobytes()
    out += linear_weights.astype("<f4").tobytes()
    out += embeddings.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2) { fprintf(stderr, "expected 2 classes\n"); return 3; }
    long expected = 16 + 4L * (C + (long)C * d * 256 + (long)d * 256 * k);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *biases = (const float *)(hd + 4);
    const float *linear_weights = biases + C;
    const float *embeddings = linear_weights + (long)C * d * 256;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float sum_v[16], sum_v2[16];  // k <= 16
    float linear_sum[2];
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        for (int u = 0; u < k; u++) { sum_v[u] = 0.0f; sum_v2[u] = 0.0f; }
        linear_sum[0] = 0.0f; linear_sum[1] = 0.0f;
        for (int j = 0; j < d; j++) {
            int v = xi[j];
            const float *emb = embeddings + ((long)j * 256 + v) * k;
            for (int u = 0; u < k; u++) {
                float e = emb[u];
                sum_v[u] += e;
                sum_v2[u] += e * e;
            }
            const float *lw = linear_weights + v;
            for (int c = 0; c < C; c++) {
                linear_sum[c] += lw[c * d * 256 + j * 256];
            }
        }
        float scores[2];
        for (int c = 0; c < C; c++) {
            float inter = 0.0f;
            for (int u = 0; u < k; u++) {
                inter += sum_v[u] * sum_v[u] - sum_v2[u];
            }
            scores[c] = biases[c] + linear_sum[c] + 0.5f * inter;
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```