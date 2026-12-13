```hypothesis
Family: label-fm (Factorization Machine with low-rank pairwise interactions).
Why: Adult income has strong feature interactions (education×occupation, marital-status×relationship) that linear models miss. FMs model all pairwise interactions via O(d·k) latent vectors (k=8), adding minimal inference cost over linear while capturing non-additive effects. The 255-bin quantile/categorical encoding maps directly to embedding tables.
Failure signal: Dev accuracy ≤ 0.8524 (label-linear) or Ir/item > 3000 (3× linear cost).
```
```python
"""Factorization Machine for tabular label tasks with byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Tunes k, lr, l2 on last 20% of train, then retrains on all.
Weights: int32 magic 0x464D5F31, d, k, C; per class: float32 bias, linear[d][256], latent[d][256][k]."""
import json, math, struct, sys

import numpy as np

SEED = 1
# Tuning grid (searched in fixed order on validation split)
K_CHOICES = (4, 8, 16)
LR_CHOICES = (0.03, 0.1, 0.01)
L2_CHOICES = (1e-4, 1e-3, 1e-2)
BATCH = 256
MAX_EPOCHS = 50
PATIENCE = 5
SAMPLES_PER_EPOCH = 600000  # for epoch count scaling


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def split_train_val(X, y, val_frac=0.2):
    n = X.shape[0]
    val_n = int(n * val_frac)
    return X[:-val_n], y[:-val_n], X[-val_n:], y[-val_n:]


def init_params(d, k, C, rng):
    # bias[C], linear[C][d][256], latent[C][d][256][k]
    scale = math.sqrt(6.0 / (256 * k))
    bias = np.zeros(C, np.float32)
    linear = (rng.uniform(-1, 1, (C, d, 256)) * 0.01).astype(np.float32)
    latent = (rng.uniform(-1, 1, (C, d, 256, k)) * scale).astype(np.float32)
    return bias, linear, latent


def forward(params, X, d, k, C):
    """Return scores [n, C] for batch X [n, d] (uint8)."""
    bias, linear, latent = params
    n = X.shape[0]
    scores = bias.astype(np.float32)[None, :] + np.zeros((n, C), np.float32)  # broadcast
    # Linear term: for each class, sum_j linear[c, j, X[:, j]]
    for c in range(C):
        for j in range(d):
            scores[:, c] += linear[c, j, X[:, j]]
    # FM interaction term per class: 0.5 * sum_f ( (sum_j v_f)^2 - sum_j v_f^2 )
    for c in range(C):
        sum_v = np.zeros((n, k), np.float32)
        sum_v2 = np.zeros((n, k), np.float32)
        for j in range(d):
            v = latent[c, j, X[:, j]]  # [n, k]
            sum_v += v
            sum_v2 += v * v
        interaction = 0.5 * np.sum(sum_v * sum_v - sum_v2, axis=1)
        scores[:, c] += interaction
    return scores


def loss_grad(scores, y, C):
    """Softmax cross-entropy loss and gradient wrt scores. Returns (loss, grad_scores [n, C])."""
    # scores: [n, C]
    max_s = scores.max(axis=1, keepdims=True)
    exp_s = np.exp(scores - max_s)
    probs = exp_s / exp_s.sum(axis=1, keepdims=True)
    n = scores.shape[0]
    loss = -np.log(probs[np.arange(n), y] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(n), y] -= 1.0
    grad /= n
    return loss, grad.astype(np.float32)


def backward(params, X, grad_scores, d, k, C, l2):
    """Compute gradients for params given grad_scores [n, C] (dL/dscore)."""
    bias, linear, latent = params
    n = X.shape[0]
    # grad_bias [C]
    g_bias = grad_scores.sum(axis=0)
    # grad_linear [C, d, 256]
    g_linear = np.zeros_like(linear)
    for c in range(C):
        for j in range(d):
            np.add.at(g_linear[c, j], X[:, j], grad_scores[:, c])
    # grad_latent [C, d, 256, k]
    g_latent = np.zeros_like(latent)
    for c in range(C):
        # sum_v [n, k] = sum_j latent[c, j, X[:, j]]
        sum_v = np.zeros((n, k), np.float32)
        for j in range(d):
            sum_v += latent[c, j, X[:, j]]
        # For each feature j, grad_latent[c, j, v, f] += grad_scores[i, c] * (sum_v[i, f] - latent[c, j, v, f])
        # where v = X[i, j]
        for j in range(d):
            v_idx = X[:, j]  # [n]
            # For each sample, add grad_scores[i,c] * (sum_v[i] - latent[c,j,v_idx[i]])
            # Vectorized via loop over k (small) or advanced indexing
            for f in range(k):
                diff = sum_v[:, f] - latent[c, j, v_idx, f]
                np.add.at(g_latent[c, j, :, f], v_idx, grad_scores[:, c] * diff)
    # L2 regularization gradients
    g_linear += l2 * linear
    g_latent += l2 * latent
    return g_bias, g_linear, g_latent


def evaluate(params, X, y, d, k, C):
    scores = forward(params, X, d, k, C)
    pred = scores.argmax(axis=1)
    return (pred == y).mean()


def train_loop(params, X_tr, y_tr, X_val, y_val, d, k, C, lr, l2, rng):
    n_tr = X_tr.shape[0]
    steps_per_epoch = max(1, n_tr // BATCH)
    max_steps = MAX_EPOCHS * steps_per_epoch
    # Adam state
    bias, linear, latent = params
    m_bias, v_bias = np.zeros_like(bias), np.zeros_like(bias)
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_lat, v_lat = np.zeros_like(latent), np.zeros_like(latent)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    best_val = -1.0
    best_params = None
    patience = PATIENCE
    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X_tr[idx], y_tr[idx]
            scores = forward(params, Xb, d, k, C)
            _, grad_scores = loss_grad(scores, yb, C)
            g_bias, g_linear, g_latent = backward(params, Xb, grad_scores, d, k, C, l2)
            t += 1
            # Adam updates
            for p, g, m, v in [(bias, g_bias, m_bias, v_bias),
                               (linear, g_linear, m_lin, v_lin),
                               (latent, g_latent, m_lat, v_lat)]:
                m *= beta1; m += (1 - beta1) * g
                v *= beta2; v += (1 - beta2) * g * g
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + eps)
        val_acc = evaluate(params, X_val, y_val, d, k, C)
        if val_acc > best_val:
            best_val = val_acc
            best_params = (bias.copy(), linear.copy(), latent.copy())
            patience = PATIENCE
        else:
            patience -= 1
            if patience == 0:
                break
    return best_params, best_val


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    # Load all training data
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    # Split for tuning
    X_tr, y_tr, X_val, y_val = split_train_val(X, y, 0.2)
    rng = np.random.default_rng(SEED)
    best_overall = None
    best_val_acc = -1.0
    best_cfg = None
    # Grid search in fixed order
    for k in K_CHOICES:
        for lr in LR_CHOICES:
            for l2 in L2_CHOICES:
                params = init_params(d, k, C, rng)
                tuned_params, val_acc = train_loop(params, X_tr, y_tr, X_val, y_val,
                                                   d, k, C, lr, l2, rng)
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    best_overall = tuned_params
                    best_cfg = (k, lr, l2)
    # Retrain on full data with best config
    k, lr, l2 = best_cfg
    params = init_params(d, k, C, rng)
    full_params, _ = train_loop(params, X, y, X_val, y_val, d, k, C, lr, l2, rng)
    bias, linear, latent = full_params
    # Pack weights
    # Magic, d, k, C
    out = struct.pack("<4i", 0x464D5F31, d, k, C)
    for c in range(C):
        out += struct.pack("<f", bias[c])
        out += linear[c].astype("<f4").tobytes()
        out += latent[c].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (feature indices 0..255). Output: 1 byte class index (argmax). */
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
    if (nw < 16 || hd[0] != 0x464D5F31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d < 1 || k < 1) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16;
    for (int c = 0; c < C; c++)
        expected += 4 * (1L + (long)d * 256 + (long)d * 256 * k);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }

        float best_score = -1e30f; unsigned char best_class = 0;
        for (int c = 0; c < C; c++) {
            float score = *p++;                     // bias
            const float *lin = p; p += d * 256;     // linear[d][256]
            const float *lat = p; p += (long)d * 256 * k; // latent[d][256][k]

            // Linear term
            for (int j = 0; j < d; j++)
                score += lin[j * 256 + xi[j]];

            // FM interaction: 0.5 * sum_f ( (sum_j v_f)^2 - sum_j v_f^2 )
            float sum_v[16]; float sum_v2[16]; // k <= 16 in our grid
            for (int f = 0; f < k; f++) { sum_v[f] = 0.0f; sum_v2[f] = 0.0f; }
            for (int j = 0; j < d; j++) {
                const float *v = lat + ((long)j * 256 + xi[j]) * k;
                for (int f = 0; f < k; f++) {
                    float vf = v[f];
                    sum_v[f] += vf;
                    sum_v2[f] += vf * vf;
                }
            }
            for (int f = 0; f < k; f++)
                score += 0.5f * (sum_v[f] * sum_v[f] - sum_v2[f]);

            if (score > best_score) { best_score = score; best_class = (unsigned char)c; }
        }
        put_rec(stdout, &best_class, 1);
    }
    return 0;
}
```