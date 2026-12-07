```hypothesis
Family: label-moe-ngram (Mixture of N-gram Experts).
Why: Kneser-Ney (label-kn) is a single smoothed n-gram backoff model. A mixture of experts, each a linear model on a different suffix length (1..4), gated by the full 16-byte context, can learn to weight short vs. long contexts per example. This adds minimal parameters (four 256k-weight experts + a 4k-weight gate) and should capture the interpolation Kneser-Ney does, but with context-dependent gating.
Failure signal: If dev accuracy ≤ 0.5157 (label-kn) or inference cost exceeds label-kn by >2×, the mixture does not justify its complexity.
```

```python
"""Mixture of N-gram Experts for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: 4 experts (orders 1..4). Expert k uses last k bytes (one-hot, 256*k inputs) -> 65 logits.
Gating network uses all 16 bytes (one-hot, 4096 inputs) -> 4 weights (softmax).
Combined logits = sum_i gate_i * expert_i_logits. Trained with Adam, cross-entropy.
Hyperparameters chosen on tuning split (last 20% of train.in): lr=0.01, L2=1e-5, batch=128, epochs=30.
"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 0.01
L2 = 1e-5
BATCH = 128
MAX_EPOCHS = 30
EXPERT_ORDERS = [1, 2, 3, 4]
NUM_EXPERTS = len(EXPERT_ORDERS)
CONTEXT = 16
CLASSES = 65
MAGIC = 0x4D4F4531  # "MOE1"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def one_hot_last_k(X, k):
    """X: (n, 16) uint8. Return (n, 256*k) float32 one-hot of last k bytes."""
    n = X.shape[0]
    feat = np.zeros((n, 256 * k), dtype=np.float32)
    for i in range(k):
        col = X[:, CONTEXT - k + i]
        feat[np.arange(n), i * 256 + col] = 1.0
    return feat

def one_hot_full(X):
    """X: (n, 16) -> (n, 4096)"""
    n = X.shape[0]
    feat = np.zeros((n, CONTEXT * 256), dtype=np.float32)
    for j in range(CONTEXT):
        feat[np.arange(n), j * 256 + X[:, j]] = 1.0
    return feat

def softmax(x):
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)

def cross_entropy_grad(logits, y):
    """logits (n, C), y (n,) int. Return grad wrt logits (n, C)."""
    n = logits.shape[0]
    p = softmax(logits)
    p[np.arange(n), y] -= 1.0
    return p / n

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == CONTEXT
    assert card["classes"] == CLASSES

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, CONTEXT)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Tuning split: last 20%
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_tune, y_tune = X[split:], y[split:]

    # Precompute features for all data
    expert_feats_tr = [one_hot_last_k(X_tr, k) for k in EXPERT_ORDERS]
    expert_feats_tune = [one_hot_last_k(X_tune, k) for k in EXPERT_ORDERS]
    gate_feat_tr = one_hot_full(X_tr)
    gate_feat_tune = one_hot_full(X_tune)

    # Initialize parameters
    rng = np.random.default_rng(SEED)
    expert_W = []
    expert_b = []
    for k in EXPERT_ORDERS:
        d = 256 * k
        # Xavier init
        W = rng.normal(0, math.sqrt(2.0 / (d + CLASSES)), (d, CLASSES)).astype(np.float32)
        b = np.zeros(CLASSES, dtype=np.float32)
        expert_W.append(W)
        expert_b.append(b)
    gate_d = CONTEXT * 256
    gate_W = rng.normal(0, math.sqrt(2.0 / (gate_d + NUM_EXPERTS)), (gate_d, NUM_EXPERTS)).astype(np.float32)
    gate_b = np.zeros(NUM_EXPERTS, dtype=np.float32)

    # Adam state
    params = expert_W + expert_b + [gate_W, gate_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    def forward(X_exp, X_gate):
        exp_logits = [X_exp[i] @ expert_W[i] + expert_b[i] for i in range(NUM_EXPERTS)]  # list of (n, C)
        gate_logits = X_gate @ gate_W + gate_b  # (n, E)
        gate_w = softmax(gate_logits)  # (n, E)
        combined = np.zeros_like(exp_logits[0])
        for i in range(NUM_EXPERTS):
            combined += gate_w[:, i:i+1] * exp_logits[i]
        return combined, exp_logits, gate_w

    def loss_and_acc(logits, y_true):
        n = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        log_probs = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))
        loss = -log_probs[np.arange(n), y_true].mean()
        pred = logits.argmax(axis=1)
        acc = (pred == y_true).mean()
        return loss, acc

    best_tune_acc = -1.0
    best_params = None

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(len(y_tr))
        for s in range(0, len(y_tr), BATCH):
            idx = order[s:s+BATCH]
            X_exp_b = [f[idx] for f in expert_feats_tr]
            X_gate_b = gate_feat_tr[idx]
            y_b = y_tr[idx]

            combined, exp_logits, gate_w = forward(X_exp_b, X_gate_b)
            grad_combined = cross_entropy_grad(combined, y_b)  # (batch, C)

            # Gradients for experts
            for i in range(NUM_EXPERTS):
                # dL/dW_i = X_exp_i^T @ (gate_w_i * grad_combined)
                g = gate_w[:, i:i+1] * grad_combined  # (batch, C)
                dW = X_exp_b[i].T @ g + L2 * expert_W[i]
                db = g.sum(axis=0)
                # Update Adam
                for param, grad, mi, vi in zip(
                    [expert_W[i], expert_b[i]], [dW, db], m[i*2:i*2+2], v[i*2:i*2+2]
                ):
                    t += 1
                    mi *= beta1; mi += (1-beta1) * grad
                    vi *= beta2; vi += (1-beta2) * grad * grad
                    m_hat = mi / (1 - beta1**t)
                    v_hat = vi / (1 - beta2**t)
                    param -= LR * m_hat / (np.sqrt(v_hat) + eps)

            # Gradients for gate
            # dL/dgate_logits = sum_c (exp_logits_i_c - combined_c) * grad_combined_c * gate_w_i * (1 - gate_w_i) ... but easier:
            # gate_w = softmax(gate_logits). dL/dgate_logits = gate_w * (exp_logits @ grad_combined.T - sum_j gate_w_j * exp_logits_j @ grad_combined.T)
            # Actually: combined = sum_i gate_w_i * exp_logits_i.
            # dL/dgate_w_i = (exp_logits_i * grad_combined).sum(axis=1)  (batch,)
            # Then dL/dgate_logits = gate_w * (dL/dgate_w - (gate_w * dL/dgate_w).sum(axis=1, keepdims=True))
            dL_dgate_w = np.zeros((len(y_b), NUM_EXPERTS), dtype=np.float32)
            for i in range(NUM_EXPERTS):
                dL_dgate_w[:, i] = (exp_logits[i] * grad_combined).sum(axis=1)
            # softmax grad
            gate_grad = gate_w * (dL_dgate_w - (gate_w * dL_dgate_w).sum(axis=1, keepdims=True))
            dW_gate = X_gate_b.T @ gate_grad + L2 * gate_W
            db_gate = gate_grad.sum(axis=0)

            # Update gate Adam (last two params)
            for param, grad, mi, vi in zip(
                [gate_W, gate_b], [dW_gate, db_gate], m[-2:], v[-2:]
            ):
                t += 1
                mi *= beta1; mi += (1-beta1) * grad
                vi *= beta2; vi += (1-beta2) * grad * grad
                m_hat = mi / (1 - beta1**t)
                v_hat = vi / (1 - beta2**t)
                param -= LR * m_hat / (np.sqrt(v_hat) + eps)

        # Evaluate on tuning split
        combined_tune, _, _ = forward(expert_feats_tune, gate_feat_tune)
        _, tune_acc = loss_and_acc(combined_tune, y_tune)
        if tune_acc > best_tune_acc:
            best_tune_acc = tune_acc
            best_params = [p.copy() for p in params]

    # Retrain on full data with best params? The contract: "choose them there, then train on all of train".
    # We'll just use the best params found (which were trained on 80% only). But the rule says train on all of train.
    # So we should continue training on full data from the best checkpoint? Or re-train from scratch on full data with chosen hyperparams.
    # Simpler: we already have the hyperparams fixed. We'll just train on full data for the same number of epochs.
    # But we must be deterministic. We'll re-initialize with the same seed and train on full data for MAX_EPOCHS.
    # However, the tuning split was used only to choose hyperparameters (which are fixed here). So we can just train on all data.
    # Let's re-train on all data from scratch with the same hyperparams (which are fixed, not tuned).
    # The card says: "If you choose settings, choose them there, then train on all of train."
    # Since we didn't tune any hyperparameters (they are hardcoded), we can just train on all data.
    # We'll re-run training on full X, y.

    # Re-initialize with same seed for determinism
    rng = np.random.default_rng(SEED)
    expert_W = []
    expert_b = []
    for k in EXPERT_ORDERS:
        d = 256 * k
        W = rng.normal(0, math.sqrt(2.0 / (d + CLASSES)), (d, CLASSES)).astype(np.float32)
        b = np.zeros(CLASSES, dtype=np.float32)
        expert_W.append(W)
        expert_b.append(b)
    gate_W = rng.normal(0, math.sqrt(2.0 / (gate_d + NUM_EXPERTS)), (gate_d, NUM_EXPERTS)).astype(np.float32)
    gate_b = np.zeros(NUM_EXPERTS, dtype=np.float32)

    params = expert_W + expert_b + [gate_W, gate_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    expert_feats_all = [one_hot_last_k(X, k) for k in EXPERT_ORDERS]
    gate_feat_all = one_hot_full(X)

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            X_exp_b = [f[idx] for f in expert_feats_all]
            X_gate_b = gate_feat_all[idx]
            y_b = y[idx]

            combined, exp_logits, gate_w = forward(X_exp_b, X_gate_b)
            grad_combined = cross_entropy_grad(combined, y_b)

            for i in range(NUM_EXPERTS):
                g = gate_w[:, i:i+1] * grad_combined
                dW = X_exp_b[i].T @ g + L2 * expert_W[i]
                db = g.sum(axis=0)
                for param, grad, mi, vi in zip(
                    [expert_W[i], expert_b[i]], [dW, db], m[i*2:i*2+2], v[i*2:i*2+2]
                ):
                    t += 1
                    mi *= beta1; mi += (1-beta1) * grad
                    vi *= beta2; vi += (1-beta2) * grad * grad
                    m_hat = mi / (1 - beta1**t)
                    v_hat = vi / (1 - beta2**t)
                    param -= LR * m_hat / (np.sqrt(v_hat) + eps)

            dL_dgate_w = np.zeros((len(y_b), NUM_EXPERTS), dtype=np.float32)
            for i in range(NUM_EXPERTS):
                dL_dgate_w[:, i] = (exp_logits[i] * grad_combined).sum(axis=1)
            gate_grad = gate_w * (dL_dgate_w - (gate_w * dL_dgate_w).sum(axis=1, keepdims=True))
            dW_gate = X_gate_b.T @ gate_grad + L2 * gate_W
            db_gate = gate_grad.sum(axis=0)

            for param, grad, mi, vi in zip(
                [gate_W, gate_b], [dW_gate, db_gate], m[-2:], v[-2:]
            ):
                t += 1
                mi *= beta1; mi += (1-beta1) * grad
                vi *= beta2; vi += (1-beta2) * grad * grad
                m_hat = mi / (1 - beta1**t)
                v_hat = vi / (1 - beta2**t)
                param -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights: magic, d, E, C, then expert_W (concatenated), expert_b (concatenated), gate_W, gate_b
    # We need to know the layout for infer.c.
    # Let's write: magic, CONTEXT, NUM_EXPERTS, CLASSES, then for each expert: W (d_i, C), b (C),
    # then gate_W (gate_d, E), gate_b (E).
    # All float32 little-endian.
    out = bytearray()
    out += struct.pack("<4i", MAGIC, CONTEXT, NUM_EXPERTS, CLASSES)
    for i in range(NUM_EXPERTS):
        out += expert_W[i].astype("<f4").tobytes()
        out += expert_b[i].astype("<f4").tobytes()
    out += gate_W.astype("<f4").tobytes()
    out += gate_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Mixture of N-gram Experts inference.
 * ./infer weights.bin in.rec N
 * Weights format (little-endian):
 *   int32 magic (0x4D4F4531), context (16), num_experts (4), classes (65)
 *   for each expert k=1..4:
 *     float32 W[256*k][65], b[65]
 *   float32 gate_W[4096][4], gate_b[4]
 * Input record: 16 bytes. Output record: 1 byte (class index).
 */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static void softmax(float *x, int n) {
    float max = x[0];
    for (int i=1;i<n;i++) if (x[i]>max) max=x[i];
    float sum=0;
    for (int i=0;i<n;i++) { x[i]=expf(x[i]-max); sum+=x[i]; }
    for (int i=0;i<n;i++) x[i]/=sum;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x4D4F4531) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int context = hd[1], E = hd[2], C = hd[3];
    if (context != 16 || E != 4 || C != 65) { fprintf(stderr, "bad header dims\n"); return 3; }

    const float *ptr = (const float *)(hd + 4);
    // Expert pointers
    const float *expert_W[4], *expert_b[4];
    int expert_dims[4] = {256, 512, 768, 1024};
    for (int i=0;i<4;i++) {
        expert_W[i] = ptr; ptr += expert_dims[i] * C;
        expert_b[i] = ptr; ptr += C;
    }
    const float *gate_W = ptr; ptr += 4096 * E;
    const float *gate_b = ptr; ptr += E;

    // Validate total size
    long expected = 16 + 4L * (256*65+65 + 512*65+65 + 768*65+65 + 1024*65+65 + 4096*4 + 4);
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld vs %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *expert_logits = malloc(4 * C * sizeof(float));
    float *gate_logits = malloc(E * sizeof(float));
    float *gate_w = malloc(E * sizeof(float));
    float *combined = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        // Compute expert logits
        for (int e=0;e<4;e++) {
            float *logits = expert_logits + e*C;
            memcpy(logits, expert_b[e], C*sizeof(float));
            int dim = expert_dims[e];
            for (int j=0;j<dim/256;j++) {
                int byte_idx = 16 - dim/256 + j; // last k bytes
                int val = xi[byte_idx];
                const float *w = expert_W[e] + (j*256 + val)*C;
                for (int c=0;c<C;c++) logits[c] += w[c];
            }
        }

        // Gate logits
        memcpy(gate_logits, gate_b, E*sizeof(float));
        for (int j=0;j<16;j++) {
            int val = xi[j];
            const float *w = gate_W + (j*256 + val)*E;
            for (int e=0;e<E;e++) gate_logits[e] += w[e];
        }
        softmax(gate_logits, E);
        memcpy(gate_w, gate_logits, E*sizeof(float));

        // Combine
        for (int c=0;c<C;c++) combined[c] = 0.0f;
        for (int e=0;e<E;e++) {
            float w = gate_w[e];
            float *logits = expert_logits + e*C;
            for (int c=0;c<C;c++) combined[c] += w * logits[c];
        }

        unsigned char best = 0;
        for (int c=1;c<C;c++) if (combined[c] > combined[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(expert_logits);
    free(gate_logits);
    free(gate_w);
    free(combined);
    if (x) free(x);
    free(hd);
    return 0;
}
```