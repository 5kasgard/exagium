```hypothesis
Propose a Factorization Machine (FM) of degree 2 with low-rank embeddings (rank k=2..8). 
FM captures pairwise feature interactions crucial for tabular data like Adult, while inference stays O(d*k) per item (d=14, k≤8). 
It should beat label-linear (logistic regression) by modeling interactions. 
Failure: dev accuracy ≤ label-linear (0.8524) or inference cost >2× label-linear.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
# Hyperparameter grid for tuning split (last 20% of train.in)
GRID = {
    'k': [2, 4, 8],
    'lr': [0.01, 0.005, 0.001],
    'l2': [1e-4, 1e-3, 1e-2],
    'epochs_search': 10,
    'batch': 64,
}
FINAL_EPOCHS = 30
MAGIC = 0x464D3231  # 'FM21'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

class Adam:
    def __init__(self, shape, lr, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr, self.beta1, self.beta2, self.eps = lr, beta1, beta2, eps
        self.m = np.zeros(shape, np.float32)
        self.v = np.zeros(shape, np.float32)
        self.t = 0
    def step(self, param, grad):
        self.t += 1
        self.m = self.beta1 * self.m + (1 - self.beta1) * grad
        self.v = self.beta2 * self.v + (1 - self.beta2) * (grad * grad)
        m_hat = self.m / (1 - self.beta1 ** self.t)
        v_hat = self.v / (1 - self.beta2 ** self.t)
        param -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

def fm_forward(indices, w, V, bias):
    # indices: (B, d) int
    B, d = indices.shape
    k = V.shape[1]
    # linear part
    linear = w[indices].sum(axis=1) + bias  # (B,)
    # interaction part: 0.5 * ( (sum v)^2 - sum v^2 )
    V_batch = V[indices]  # (B, d, k)
    sum_vec = V_batch.sum(axis=1)  # (B, k)
    sum_sq = (V_batch ** 2).sum(axis=1)  # (B, k)
    interaction = 0.5 * ((sum_vec ** 2 - sum_sq).sum(axis=1))  # (B,)
    return linear + interaction

def train_fm(X, y, val_X, val_y, k, lr, l2, epochs, batch, rng):
    n, d = X.shape
    n_vals = d * 256
    # parameters
    w = np.zeros(n_vals, np.float32)
    V = rng.normal(0, 0.01, (n_vals, k)).astype(np.float32)
    bias = np.float32(0.0)
    # Adam optimizers
    opt_w = Adam(w.shape, lr)
    opt_V = Adam(V.shape, lr)
    opt_b = Adam((), lr)
    # field offsets
    field_off = np.arange(d) * 256
    # training loop
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s+batch]
            xb = X[idx]  # (B, d)
            yb = y[idx]  # (B,)
            B = len(idx)
            # indices into flat embedding tables
            indices = xb + field_off  # (B, d)
            # forward
            scores = fm_forward(indices, w, V, bias)
            sig = 1.0 / (1.0 + np.exp(-scores))
            grad = (sig - yb).astype(np.float32)  # (B,)
            # gradients
            g_bias = grad.mean()
            # linear weights gradient
            g_w = np.zeros_like(w)
            np.add.at(g_w, indices.ravel(), np.repeat(grad, d) / B)
            g_w += l2 * w
            # embedding gradients
            V_batch = V[indices]  # (B, d, k)
            sum_vec = V_batch.sum(axis=1)  # (B, k)
            # grad_V = grad[:, None, None] * (sum_vec[:, None, :] - V_batch)
            g_V = np.zeros_like(V)
            # vectorized over features
            for j in range(d):
                idx_j = indices[:, j]  # (B,)
                v_j = V_batch[:, j]    # (B, k)
                g_vj = grad[:, None] * (sum_vec - v_j) / B  # (B, k)
                np.add.at(g_V, idx_j, g_vj)
            g_V += l2 * V
            # Adam updates
            opt_b.step(bias, g_bias)
            opt_w.step(w, g_w)
            opt_V.step(V, g_V)
    # validation accuracy
    val_indices = val_X + field_off
    val_scores = fm_forward(val_indices, w, V, bias)
    val_pred = (val_scores > 0).astype(np.int64)
    acc = (val_pred == val_y).mean()
    return acc, w, V, bias

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    n = X.shape[0]
    # split: last 20% for tuning
    split = int(0.8 * n)
    tr_X, tr_y = X[:split], y[:split]
    val_X, val_y = X[split:], y[split:]
    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_cfg = None
    best_params = None
    print("Hyperparameter search on tuning split...", file=sys.stderr)
    for k in GRID['k']:
        for lr in GRID['lr']:
            for l2 in GRID['l2']:
                acc, w, V, bias = train_fm(tr_X, tr_y, val_X, val_y, k, lr, l2,
                                             GRID['epochs_search'], GRID['batch'], rng)
                print(f"  k={k} lr={lr} l2={l2} -> val_acc={acc:.4f}", file=sys.stderr)
                if acc > best_acc:
                    best_acc = acc
                    best_cfg = (k, lr, l2)
                    best_params = (w.copy(), V.copy(), bias)
    print(f"Best config: k={best_cfg[0]} lr={best_cfg[1]} l2={best_cfg[2]} val_acc={best_acc:.4f}", file=sys.stderr)
    # Retrain on full data with best config
    k, lr, l2 = best_cfg
    print("Retraining on full dataset...", file=sys.stderr)
    _, w_full, V_full, bias_full = train_fm(X, y, val_X, val_y, k, lr, l2,
                                             FINAL_EPOCHS, GRID['batch'], rng)
    # Save weights
    n_vals = d * 256
    # Validate sizes
    assert w_full.shape == (n_vals,)
    assert V_full.shape == (n_vals, k)
    # Pack: magic, d, k, C=2, bias, w, V
    out = struct.pack("<4i", MAGIC, d, k, 2)
    out += np.array([bias_full], dtype=np.float32).tobytes()
    out += w_full.astype("<f4").tobytes()
    out += V_full.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x464D3231) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || d != 14 || k < 1 || k > 8) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L + 4L * d * 256 + 4L * d * 256 * k;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *p = (const float *)(hd + 4);
    float bias = p[0];
    const float *w = p + 1;
    const float *V = w + d * 256;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_vec = malloc(k * sizeof(float));
    float *sum_sq = malloc(k * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        // initialize accumulators
        for (int u = 0; u < k; u++) { sum_vec[u] = 0.0f; sum_sq[u] = 0.0f; }
        float linear = bias;
        for (int j = 0; j < d; j++) {
            int idx = j * 256 + xi[j];
            linear += w[idx];
            const float *v = V + (long)idx * k;
            for (int u = 0; u < k; u++) {
                float val = v[u];
                sum_vec[u] += val;
                sum_sq[u] += val * val;
            }
        }
        float inter = 0.0f;
        for (int u = 0; u < k; u++) {
            float sv = sum_vec[u];
            inter += 0.5f * (sv * sv - sum_sq[u]);
        }
        float score = linear + inter;
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```