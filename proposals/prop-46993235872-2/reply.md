```hypothesis
Family: label-fm (factorization machine). It models pairwise feature interactions via low-rank embeddings, which is crucial for tabular data where combinations of categorical values (e.g., education×occupation) are predictive. With 14 features and embedding size k=4, it adds only ~14k parameters over linear, keeping inference fast (O(d·k) per item). It should beat label-linear (0.8524) by capturing interactions that linear models miss. If dev accuracy ≤0.8524 or inference cost exceeds label-linear by >2×, the hypothesis fails.
```

```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: uint32 magic 0x464D3130, int32 d, k, C; float32 bias, linear[d*256], embed[d*256*k]."""
import json, math, struct, sys

import numpy as np

SEED = 1
# Hyperparameter grid for tuning split (last 20% of train.in)
K_CHOICES = [2, 4, 8]
LR_CHOICES = [0.01, 0.03]
L2_CHOICES = [1e-4, 1e-3]
BATCH = 64
MAX_EPOCHS = 100
SAMPLES = 600000  # max samples seen (like label-linear)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

class FM:
    def __init__(self, d, k, C, rng):
        self.d, self.k, self.C = d, k, C
        self.bias = np.float32(0.0)
        self.linear = np.zeros((d, 256), dtype=np.float32)
        self.embed = (rng.normal(0, 0.01, (d, 256, k))).astype(np.float32)
        # Adam states
        self.m_bias = np.float32(0.0); self.v_bias = np.float32(0.0)
        self.m_lin = np.zeros_like(self.linear); self.v_lin = np.zeros_like(self.linear)
        self.m_emb = np.zeros_like(self.embed); self.v_emb = np.zeros_like(self.embed)
        self.t = 0

    def forward(self, X):  # X: (n, d) uint8
        n = X.shape[0]
        scores = np.full(n, self.bias, dtype=np.float32)
        # linear part
        for j in range(self.d):
            scores += self.linear[j, X[:, j]]
        # interaction part via sum-of-embeddings trick
        if self.k > 0:
            sum_emb = np.zeros((n, self.k), dtype=np.float32)
            sq_sum_emb = np.zeros((n, self.k), dtype=np.float32)
            for j in range(self.d):
                e = self.embed[j, X[:, j]]  # (n, k)
                sum_emb += e
                sq_sum_emb += e * e
            interaction = 0.5 * np.sum(sum_emb * sum_emb - sq_sum_emb, axis=1)
            scores += interaction
        return scores

    def predict(self, X):
        scores = self.forward(X)
        return (scores > 0).astype(np.int64)

    def loss_grad(self, X, y):
        n = X.shape[0]
        scores = self.forward(X)
        # binary cross-entropy with logits gradient: p - y where p = sigmoid(score)
        p = 1.0 / (1.0 + np.exp(-scores))
        g = (p - y).astype(np.float32)  # (n,)
        # gradients
        g_bias = g.mean()
        g_lin = np.zeros_like(self.linear)
        g_emb = np.zeros_like(self.embed)
        # For embeddings, we need sum of other embeddings per example
        if self.k > 0:
            sum_emb = np.zeros((n, self.k), dtype=np.float32)
            for j in range(self.d):
                sum_emb += self.embed[j, X[:, j]]
        for j in range(self.d):
            idx = X[:, j]
            g_lin[j, idx] += g
            if self.k > 0:
                # dL/de_j = g * (sum_emb - e_j)
                e_j = self.embed[j, idx]  # (n, k)
                grad_emb_j = g[:, None] * (sum_emb - e_j)  # (n, k)
                # accumulate per (j, value)
                for val in range(256):
                    mask = (idx == val)
                    if np.any(mask):
                        g_emb[j, val] += grad_emb_j[mask].sum(axis=0)
        return g_bias, g_lin, g_emb

    def update(self, g_bias, g_lin, g_emb, lr, l2, beta1=0.9, beta2=0.999, eps=1e-8):
        self.t += 1
        # bias
        gr = g_bias + l2 * self.bias
        self.m_bias = beta1 * self.m_bias + (1 - beta1) * gr
        self.v_bias = beta2 * self.v_bias + (1 - beta2) * gr * gr
        m_hat = self.m_bias / (1 - beta1 ** self.t)
        v_hat = self.v_bias / (1 - beta2 ** self.t)
        self.bias -= lr * m_hat / (np.sqrt(v_hat) + eps)
        # linear
        gr = g_lin + l2 * self.linear
        self.m_lin = beta1 * self.m_lin + (1 - beta1) * gr
        self.v_lin = beta2 * self.v_lin + (1 - beta2) * gr * gr
        m_hat = self.m_lin / (1 - beta1 ** self.t)
        v_hat = self.v_lin / (1 - beta2 ** self.t)
        self.linear -= lr * m_hat / (np.sqrt(v_hat) + eps)
        # embed
        gr = g_emb + l2 * self.embed
        self.m_emb = beta1 * self.m_emb + (1 - beta1) * gr
        self.v_emb = beta2 * self.v_emb + (1 - beta2) * gr * gr
        m_hat = self.m_emb / (1 - beta1 ** self.t)
        v_hat = self.v_emb / (1 - beta2 ** self.t)
        self.embed -= lr * m_hat / (np.sqrt(v_hat) + eps)

def train_model(X_tr, y_tr, X_val, y_val, d, C, rng):
    best_acc = -1
    best_params = None
    best_state = None
    for k in K_CHOICES:
        for lr in LR_CHOICES:
            for l2 in L2_CHOICES:
                model = FM(d, k, C, rng)
                n = X_tr.shape[0]
                epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
                for _ in range(epochs):
                    order = rng.permutation(n)
                    for s in range(0, n, BATCH):
                        idx = order[s:s+BATCH]
                        g_bias, g_lin, g_emb = model.loss_grad(X_tr[idx], y_tr[idx])
                        model.update(g_bias, g_lin, g_emb, lr, l2)
                # validate
                pred = model.predict(X_val)
                acc = (pred == y_val).mean()
                if acc > best_acc:
                    best_acc = acc
                    best_params = (k, lr, l2)
                    best_state = (model.bias.copy(), model.linear.copy(), model.embed.copy())
    print(f"Best hyperparams: k={best_params[0]}, lr={best_params[1]}, l2={best_params[2]}, val_acc={best_acc:.4f}", file=sys.stderr)
    # retrain on full data with best hyperparams
    k, lr, l2 = best_params
    model = FM(d, k, C, rng)
    model.bias, model.linear, model.embed = best_state
    n_full = X_tr.shape[0] + X_val.shape[0]
    X_full = np.concatenate([X_tr, X_val], axis=0)
    y_full = np.concatenate([y_tr, y_val], axis=0)
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_full))
    for _ in range(epochs):
        order = rng.permutation(n_full)
        for s in range(0, n_full, BATCH):
            idx = order[s:s+BATCH]
            g_bias, g_lin, g_emb = model.loss_grad(X_full[idx], y_full[idx])
            model.update(g_bias, g_lin, g_emb, lr, l2)
    return model

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    rng = np.random.default_rng(SEED)
    # split last 20% for tuning
    n = X.shape[0]
    split = int(0.8 * n)
    X_tr, X_val = X[:split], X[split:]
    y_tr, y_val = y[:split], y[split:]
    model = train_model(X_tr, y_tr, X_val, y_val, d, C, rng)
    # serialize
    magic = 0x464D3130
    k = model.k
    out = struct.pack("<4i", magic, d, k, C)
    out += np.array([model.bias], dtype=np.float32).tobytes()
    out += model.linear.astype("<f4").tobytes()
    out += model.embed.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: one byte class index (0 or 1). */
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
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || d < 1 || k < 0 || k > 16) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16 + 4L * (1 + (long)d * 256 + (long)d * 256 * k);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *bias = (const float *)(hd + 4);
    const float *linear = bias + 1;
    const float *embed = linear + (long)d * 256;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_emb = malloc(sizeof(float) * k);
    float *sq_sum_emb = malloc(sizeof(float) * k);
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        float score = bias[0];
        // linear part
        for (int j = 0; j < d; j++) score += linear[(long)j * 256 + xi[j]];
        // interaction part
        if (k > 0) {
            memset(sum_emb, 0, sizeof(float) * k);
            memset(sq_sum_emb, 0, sizeof(float) * k);
            for (int j = 0; j < d; j++) {
                const float *e = embed + ((long)j * 256 + xi[j]) * k;
                for (int l = 0; l < k; l++) {
                    sum_emb[l] += e[l];
                    sq_sum_emb[l] += e[l] * e[l];
                }
            }
            float inter = 0.0f;
            for (int l = 0; l < k; l++) inter += sum_emb[l] * sum_emb[l] - sq_sum_emb[l];
            score += 0.5f * inter;
        }
        unsigned char cls = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```