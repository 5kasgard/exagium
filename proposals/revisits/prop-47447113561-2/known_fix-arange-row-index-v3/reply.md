```hypothesis
Factorization Machine (degree 2) with low-rank embeddings (k=2–4). FMs capture pairwise feature interactions crucial for tabular data (e.g., education×occupation) while keeping parameters small (~10k). Training uses Adam on logistic loss; inference exploits the sum-of-vectors trick for O(d·k) cost (d=14, k=2). Expects to beat label-linear (0.8524) on dev accuracy at similar or lower CPU cost. Failure if dev accuracy ≤0.8524 or instructions/item exceed label-linear by >20%.
```

```python
"""Factorization Machine (degree 2) for tabular classification.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Encodes each of the 14 byte features as a categorical with 256 values.
Model: bias + linear weights + pairwise interactions via k-dim embeddings.
Hyperparameters chosen on last 20% of train.in (tuning split), then retrained on all data.
Weights format: magic 0x464D5F31, d, k, C, bias, linear[d][256], emb[d][256][k] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

SEED = 1
# Hyperparameter grid for tuning
K_CHOICES = [2, 4]
LR_CHOICES = [0.03, 0.1]
L2_CHOICES = [1e-4, 1e-3]
EPOCHS_TUNE = 15
EPOCHS_FULL = 40
BATCH = 256
SAMPLES_PER_EPOCH = 600000  # not used directly, we just do epochs


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def fm_forward(X_idx, bias, W, V):
    """X_idx: (n, d) int32. Returns logits (n,)."""
    n, d = X_idx.shape
    k = V.shape[2]
    # Linear part
    lin = bias + np.sum(W[np.arange(d), X_idx.T].T, axis=1)  # (n,)
    # Interaction part: 0.5 * ( (sum V)^2 - sum V^2 )
    emb = V[np.arange(d), X_idx.T]  # (d, n, k) -> transpose to (n, d, k)
    emb = emb.transpose(1, 0, 2)    # (n, d, k)
    sum_emb = np.sum(emb, axis=1)   # (n, k)
    sum_sq_emb = np.sum(emb * emb, axis=1)
    inter = 0.5 * np.sum(sum_emb * sum_emb - sum_sq_emb, axis=1)
    return lin + inter


def fm_backward(X_idx, y, bias, W, V, logits):
    """Compute gradients for a batch. Returns (gb, gW, gV)."""
    n, d = X_idx.shape
    k = V.shape[2]
    # Logistic loss gradient: sigmoid(logits) - y
    probs = 1.0 / (1.0 + np.exp(-logits))
    grad = (probs - y).astype(np.float32)  # (n,)

    # Gradient for bias
    gb = np.mean(grad)

    # Gradient for linear weights W
    gW = np.zeros_like(W)
    for i in range(d):
        vals = X_idx[:, i]
        np.add.at(gW[i], vals, grad)  # sum over samples
    gW /= n

    # Gradient for embeddings V
    gV = np.zeros_like(V)
    # Precompute sum_emb for each sample
    emb = V[np.arange(d), X_idx.T].transpose(1, 0, 2)  # (n, d, k)
    sum_emb = np.sum(emb, axis=1)  # (n, k)
    for i in range(d):
        vals = X_idx[:, i]
        vi = V[i, vals]  # (n, k)
        # Interaction gradient w.r.t. vi: grad * (sum_emb - vi)
        g_vi = grad[:, None] * (sum_emb - vi)  # (n, k)
        np.add.at(gV[i], vals, g_vi)
    gV /= n

    return gb, gW, gV


def train_fm(X_idx, y, k, lr, l2, epochs, rng):
    n, d = X_idx.shape
    C = 2
    # Initialize
    bias = np.float32(0.0)
    W = rng.normal(0, 0.01, (d, 256)).astype(np.float32)
    V = rng.normal(0, 0.01, (d, 256, k)).astype(np.float32)

    # Adam state
    mb, mW, mV = 0.0, np.zeros_like(W), np.zeros_like(V)
    vb, vW, vV = 0.0, np.zeros_like(W), np.zeros_like(V)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X_idx[idx]
            yb = y[idx]

            logits = fm_forward(xb, bias, W, V)
            gb, gW, gV = fm_backward(xb, yb, bias, W, V, logits)

            # L2 regularization on W and V
            gW += l2 * W
            gV += l2 * V

            t += 1
            # Adam updates
            mb = beta1 * mb + (1 - beta1) * gb
            vb = beta2 * vb + (1 - beta2) * (gb * gb)
            mW = beta1 * mW + (1 - beta1) * gW
            vW = beta2 * vW + (1 - beta2) * (gW * gW)
            mV = beta1 * mV + (1 - beta1) * gV
            vV = beta2 * vV + (1 - beta2) * (gV * gV)

            bias -= lr * (mb / (1 - beta1 ** t)) / (np.sqrt(vb / (1 - beta2 ** t)) + eps)
            W -= lr * (mW / (1 - beta1 ** t)) / (np.sqrt(vW / (1 - beta2 ** t)) + eps)
            V -= lr * (mV / (1 - beta1 ** t)) / (np.sqrt(vV / (1 - beta2 ** t)) + eps)

    return bias, W, V


def evaluate(X_idx, y, bias, W, V):
    logits = fm_forward(X_idx, bias, W, V)
    preds = (logits > 0).astype(np.int64)
    return np.mean(preds == y)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2

    X_bytes = b"".join(records(sys.argv[2]))
    X = np.frombuffer(X_bytes, dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    n = X.shape[0]
    split = int(0.8 * n)
    X_train, X_valid = X[:split], X[split:]
    y_train, y_valid = y[:split], y[split:]

    rng = np.random.default_rng(SEED)

    best_acc = -1.0
    best_cfg = None
    best_params = None

    # Grid search on tuning split
    for k in K_CHOICES:
        for lr in LR_CHOICES:
            for l2 in L2_CHOICES:
                bias, W, V = train_fm(X_train, y_train, k, lr, l2, EPOCHS_TUNE, rng)
                acc = evaluate(X_valid, y_valid, bias, W, V)
                if acc > best_acc:
                    best_acc = acc
                    best_cfg = (k, lr, l2)
                    best_params = (bias.copy(), W.copy(), V.copy())

    print(f"Best tuning acc: {best_acc:.4f} with k={best_cfg[0]}, lr={best_cfg[1]}, l2={best_cfg[2]}", file=sys.stderr)

    # Retrain on full data
    k, lr, l2 = best_cfg
    bias, W, V = train_fm(X, y, k, lr, l2, EPOCHS_FULL, rng)

    # Write weights.bin
    # Header: magic, d, k, C
    magic = 0x464D5F31  # "FM_1"
    hdr = struct.pack("<4I", magic, d, k, C)
    # bias (float32)
    bias_bytes = struct.pack("<f", bias)
    # W: d * 256 floats
    W_bytes = W.astype("<f4").tobytes()
    # V: d * 256 * k floats
    V_bytes = V.astype("<f4").tobytes()

    with open(sys.argv[4], "wb") as f:
        f.write(hdr)
        f.write(bias_bytes)
        f.write(W_bytes)
        f.write(V_bytes)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine (degree 2) inference for label tasks.
 * ./infer weights.bin in.rec N
 * Each input record: d bytes (d=14). Output: one byte class (0 or 1). */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464D5F31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || k <= 0 || k > 8 || d != 14) { fprintf(stderr, "bad weights dims\n"); return 3; }

    // Expected file size: 16 (header) + 4 (bias) + 4*d*256 (W) + 4*d*256*k (V)
    long expected = 16 + 4 + 4L * d * 256 + 4L * d * 256 * k;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *W = bias + 1;
    const float *V = W + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_emb = malloc(sizeof(float) * k);
    float *sum_sq_emb = malloc(sizeof(float) * k);

    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }

        float logit = bias[0];
        // Linear part
        for (int j = 0; j < d; j++) {
            logit += W[(long)j * 256 + xi[j]];
        }
        // Interaction part
        for (int f = 0; f < k; f++) {
            sum_emb[f] = 0.0f;
            sum_sq_emb[f] = 0.0f;
        }
        for (int j = 0; j < d; j++) {
            const float *v = V + ((long)j * 256 + xi[j]) * k;
            for (int f = 0; f < k; f++) {
                float val = v[f];
                sum_emb[f] += val;
                sum_sq_emb[f] += val * val;
            }
        }
        for (int f = 0; f < k; f++) {
            logit += 0.5f * (sum_emb[f] * sum_emb[f] - sum_sq_emb[f]);
        }

        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }

    free(sum_emb);
    free(sum_sq_emb);
    return 0;
}
```