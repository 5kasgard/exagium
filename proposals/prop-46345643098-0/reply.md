```hypothesis
Factorization Machine (FM) with latent dimension k=4 captures pairwise feature interactions crucial for Adult (e.g., education×occupation). FMs excel on tabular categorical data and add only O(d·k) inference cost per item. Expect dev accuracy >0.855 (beating label-linear's 0.8524) with <2× label-linear's CPU cost. If accuracy ≤0.855 or cost >2×, the hypothesis fails.
```

```python
"""Factorization Machine for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 42), single thread, stdlib+numpy only.
Weights format: magic 0x464D4C31, d, k, C; float32 bias[C], linear[d][256][C], latent[d][256][C][k]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
SEED = 42
LR = 0.01
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 50
K = 4          # latent dimension
VAL_FRAC = 0.2 # last 20% for validation

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    # Load data
    X_bytes = b"".join(records(sys.argv[2]))
    y_bytes = b"".join(records(sys.argv[3]))
    X = np.frombuffer(X_bytes, dtype=np.uint8).reshape(-1, d)
    y = np.frombuffer(y_bytes, dtype=np.uint8)  # 0 or 1
    n = X.shape[0]
    # Split: last 20% for validation (file order)
    val_start = int(n * (1 - VAL_FRAC))
    X_train, X_val = X[:val_start], X[val_start:]
    y_train, y_val = y[:val_start], y[val_start:]
    n_train = X_train.shape[0]

    rng = np.random.default_rng(SEED)
    # Parameters: bias[C], linear[d,256,C], latent[d,256,C,K]
    bias = np.zeros(C, np.float32)
    linear = rng.normal(0, 0.01, (d, 256, C)).astype(np.float32)
    latent = rng.normal(0, 0.01, (d, 256, C, K)).astype(np.float32)
    params = [bias, linear, latent]
    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(X_batch):
        """Returns scores (batch, C) and caches for backward."""
        bsz = X_batch.shape[0]
        # Linear part: bias + sum_j linear[j, x_j, :]
        scores = bias[None, :] + np.sum(linear[np.arange(d)[None, :], X_batch[:, :, None], :], axis=1)  # (bsz, C)
        # FM interaction per class
        # Gather latent vectors: (bsz, d, C, K)
        lat = latent[np.arange(d)[None, :], X_batch[:, :, None, None], :, :]  # (bsz, d, C, K)
        sum_v = np.sum(lat, axis=1)          # (bsz, C, K)
        sum_v_sq = np.sum(lat * lat, axis=1) # (bsz, C, K)
        inter = 0.5 * np.sum(sum_v * sum_v - sum_v_sq, axis=2)  # (bsz, C)
        scores += inter
        return scores, lat, sum_v, sum_v_sq

    def loss_grad(scores, y_batch):
        """Cross-entropy gradient wrt scores."""
        bsz = scores.shape[0]
        # Softmax
        max_s = np.max(scores, axis=1, keepdims=True)
        exp_s = np.exp(scores - max_s)
        probs = exp_s / np.sum(exp_s, axis=1, keepdims=True)
        probs[np.arange(bsz), y_batch] -= 1.0
        return probs / bsz  # (bsz, C)

    def backward(grad_scores, lat, sum_v):
        """Gradients for bias, linear, latent."""
        bsz = grad_scores.shape[0]
        # bias gradient
        g_bias = np.sum(grad_scores, axis=0)  # (C,)
        # linear gradient: for each feature j, each value v, each class c
        # We'll accumulate using scatter-add via advanced indexing
        g_linear = np.zeros_like(linear)
        # For each feature j, we add grad_scores[:, c] to g_linear[j, X_batch[:, j], c]
        for j in range(d):
            idx = X_batch[:, j]  # (bsz,)
            # Vectorized: use np.add.at
            np.add.at(g_linear[j], (idx, slice(None)), grad_scores)  # (256, C) += (bsz, C) -> needs broadcasting
        # latent gradient
        g_latent = np.zeros_like(latent)
        # grad_interaction = grad_scores (bsz, C)
        # d(inter)/d(latent) = sum_v - lat  (per class, per latent dim)
        # So for each sample, feature, class, latent: grad = grad_scores[sample, class] * (sum_v[sample, class] - lat[sample, feature, class])
        # We'll loop over features for simplicity (d=14 small)
        for j in range(d):
            idx = X_batch[:, j]  # (bsz,)
            lat_j = lat[:, j, :, :]  # (bsz, C, K)
            # For each class c, latent dim l:
            # g_latent[j, idx, c, l] += grad_scores[:, c] * (sum_v[:, c, l] - lat_j[:, c, l])
            for c in range(C):
                factor = grad_scores[:, c]  # (bsz,)
                diff = sum_v[:, c, :] - lat_j[:, c, :]  # (bsz, K)
                # We need to add factor[:, None] * diff to g_latent[j, idx, c, :]
                # Use np.add.at with broadcasting
                # Reshape factor to (bsz, 1) and diff to (bsz, K)
                # Target: g_latent[j, idx, c, :]  (256, K) but we only update rows idx
                # We'll do a loop over latent dims? K=4 small, but bsz may be large.
                # Use np.add.at on the last dimension:
                for l in range(K):
                    np.add.at(g_latent[j, :, c, l], idx, factor * diff[:, l])
        return g_bias, g_linear, g_latent

    # Validation function
    def eval_acc(X_data, y_data):
        correct = 0
        for s in range(0, len(X_data), BATCH):
            xb = X_data[s:s+BATCH]
            yb = y_data[s:s+BATCH]
            scores, _, _, _ = forward(xb)
            pred = np.argmax(scores, axis=1)
            correct += np.sum(pred == yb)
        return correct / len(X_data)

    best_val_acc = -1
    best_epoch = 0
    best_params = None

    # Training loop on train split
    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n_train)
        for s in range(0, n_train, BATCH):
            idx = order[s:s+BATCH]
            global X_batch, y_batch
            X_batch, y_batch = X_train[idx], y_train[idx]
            scores, lat, sum_v, sum_v_sq = forward(X_batch)
            grad_scores = loss_grad(scores, y_batch)
            g_bias, g_linear, g_latent = backward(grad_scores, lat, sum_v)
            # Add L2 regularization
            g_bias += L2 * bias
            g_linear += L2 * linear
            g_latent += L2 * latent
            grads = [g_bias, g_linear, g_latent]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        # Validation
        val_acc = eval_acc(X_val, y_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch + 1
            best_params = [p.copy() for p in params]
        # Early stopping if no improvement for 5 epochs
        if epoch - best_epoch >= 5:
            break

    # Retrain on full data for best_epoch epochs
    if best_params is not None:
        bias, linear, latent = best_params
    else:
        # Fallback: reinitialize
        bias = np.zeros(C, np.float32)
        linear = rng.normal(0, 0.01, (d, 256, C)).astype(np.float32)
        latent = rng.normal(0, 0.01, (d, 256, C, K)).astype(np.float32)
    params = [bias, linear, latent]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for epoch in range(best_epoch):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            X_batch, y_batch = X[idx], y[idx]
            scores, lat, sum_v, sum_v_sq = forward(X_batch)
            grad_scores = loss_grad(scores, y_batch)
            g_bias, g_linear, g_latent = backward(grad_scores, lat, sum_v)
            g_bias += L2 * bias
            g_linear += L2 * linear
            g_latent += L2 * latent
            grads = [g_bias, g_linear, g_latent]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    magic = 0x464D4C31  # "FML1"
    header = struct.pack("<4i", magic, d, K, C)
    out = header
    out += bias.astype("<f4").tobytes()
    out += linear.astype("<f4").tobytes()
    out += latent.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output record: 1 byte class index. */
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || K < 1) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16
        + 4L * C
        + 4L * d * 256 * C
        + 4L * d * 256 * C * K;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *linear = bias + C;
    const float *latent = linear + (long)d * 256 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    float *sum_v = malloc(sizeof(float) * C * K);
    float *sum_v_sq = malloc(sizeof(float) * C * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Initialize scores with bias
        for (int c = 0; c < C; c++) scores[c] = bias[c];
        // Zero accumulators
        for (int c = 0; c < C; c++)
            for (int l = 0; l < K; l++) {
                sum_v[c * K + l] = 0.0f;
                sum_v_sq[c * K + l] = 0.0f;
            }

        // Loop over features
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *lin_ptr = linear + ((long)j * 256 + v) * C;
            const float *lat_ptr = latent + ((long)j * 256 + v) * C * K;
            for (int c = 0; c < C; c++) {
                scores[c] += lin_ptr[c];
                for (int l = 0; l < K; l++) {
                    float lv = lat_ptr[c * K + l];
                    sum_v[c * K + l] += lv;
                    sum_v_sq[c * K + l] += lv * lv;
                }
            }
        }

        // Add interaction term
        for (int c = 0; c < C; c++) {
            float inter = 0.0f;
            for (int l = 0; l < K; l++) {
                float sv = sum_v[c * K + l];
                inter += sv * sv - sum_v_sq[c * K + l];
            }
            scores[c] += 0.5f * inter;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++)
            if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```