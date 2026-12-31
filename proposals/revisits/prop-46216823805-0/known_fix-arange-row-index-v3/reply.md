```hypothesis
Family: label-fm (factorization machine with binary logit output).  
Why: Adult has 14 categorical/ordinal features; pairwise interactions (e.g., education×occupation) are known to help. A rank‑k FM adds only O(d·k) parameters per value and computes the interaction in O(d·k) time, so it should beat label‑linear accuracy while staying far cheaper than label‑mlp16.  
Failure: If best k≥32 makes inference slower than label‑linear, or if dev accuracy ≤0.8524.
```

```python
"""Factorization Machine for binary classification on tabular byte data.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Weights format (little-endian):
  magic=0x464D3100 (\"FM1\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\" as 4 int32? but we use one int32 magic)
  Actually we pack: int32 magic, int32 d, int32 k, int32 C (always 2 for binary, but we keep for extensibility)
  Then float32 linear[d*256], float32 embed[d*256*k], float32 bias.
  Total size = 16 + 4*(d*256 + d*256*k + 1)
"""
import json, math, struct, sys

import numpy as np

# Hyperparameters (same as label-linear for Adam)
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
# Candidate k values to try on tuning split
K_CANDIDATES = [2, 4, 8, 16, 32]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def train_fm(X, y, k, rng, n_epochs):
    """Train FM on given data, return (linear, embed, bias)."""
    n, d = X.shape
    # Initialize parameters
    linear = np.zeros((d, 256), dtype=np.float32)
    embed = (rng.normal(0, 0.01, (d, 256, k))).astype(np.float32)
    bias = np.float32(0.0)
    # Adam state
    m_lin = np.zeros_like(linear)
    v_lin = np.zeros_like(linear)
    m_emb = np.zeros_like(embed)
    v_emb = np.zeros_like(embed)
    m_bias = np.float32(0.0)
    v_bias = np.float32(0.0)
    t = 0
    for epoch in range(n_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]          # (B, d) uint8
            yb = y[idx]          # (B,) int64
            B = len(yb)
            # Forward
            # Linear part
            lin_out = bias + np.sum(linear[np.arange(d), xb.T], axis=0)  # (B,)
            # Interaction part
            # emb_vals shape (B, d, k)
            emb_vals = embed[np.arange(d), xb.T]  # (d, B, k) -> transpose to (B, d, k)
            emb_vals = np.transpose(emb_vals, (1, 0, 2))
            sum_v = np.sum(emb_vals, axis=1)      # (B, k)
            sum_sq_v = np.sum(emb_vals**2, axis=1) # (B, k)
            inter = 0.5 * np.sum(sum_v**2 - sum_sq_v, axis=1)  # (B,)
            logit = lin_out + inter
            # Loss gradient: dL/dlogit = sigmoid(logit) - y
            sig = 1.0 / (1.0 + np.exp(-logit))
            grad_logit = (sig - yb).astype(np.float32)  # (B,)
            # Gradients
            # Linear: for each feature j, value v, add grad_logit[b]
            # We can accumulate via np.add.at
            grad_lin = np.zeros_like(linear)
            for j in range(d):
                np.add.at(grad_lin[j], xb[:, j], grad_logit)
            grad_lin += L2 * linear
            # Embedding: grad_emb[j, v, :] += grad_logit[b] * (sum_v[b, :] - emb_vals[b, j, :])
            grad_emb = np.zeros_like(embed)
            for j in range(d):
                # For each sample b, we need to add grad_logit[b] * (sum_v[b] - emb_vals[b, j])
                # Vectorized: (B, k) * (B, k) -> (B, k)
                diff = sum_v - emb_vals[:, j, :]  # (B, k)
                # Multiply each row by grad_logit[b]
                diff *= grad_logit[:, None]
                # Accumulate per value v
                np.add.at(grad_emb[j], xb[:, j], diff)
            grad_emb += L2 * embed
            # Bias
            grad_bias = np.float32(np.sum(grad_logit))
            # Adam update
            t += 1
            # Linear
            m_lin = 0.9 * m_lin + 0.1 * grad_lin
            v_lin = 0.999 * v_lin + 0.001 * grad_lin * grad_lin
            m_hat = m_lin / (1 - 0.9**t)
            v_hat = v_lin / (1 - 0.999**t)
            linear -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
            # Embed
            m_emb = 0.9 * m_emb + 0.1 * grad_emb
            v_emb = 0.999 * v_emb + 0.001 * grad_emb * grad_emb
            m_hat_e = m_emb / (1 - 0.9**t)
            v_hat_e = v_emb / (1 - 0.999**t)
            embed -= LR * m_hat_e / (np.sqrt(v_hat_e) + 1e-8)
            # Bias
            m_bias = 0.9 * m_bias + 0.1 * grad_bias
            v_bias = 0.999 * v_bias + 0.001 * grad_bias * grad_bias
            m_hat_b = m_bias / (1 - 0.9**t)
            v_hat_b = v_bias / (1 - 0.999**t)
            bias -= LR * m_hat_b / (np.sqrt(v_hat_b) + 1e-8)
    return linear, embed, bias

def evaluate(X, y, linear, embed, bias, k):
    n = X.shape[0]
    # Batch evaluation for speed
    B = 1024
    correct = 0
    for s in range(0, n, B):
        xb = X[s:s+B]
        yb = y[s:s+B]
        lin_out = bias + np.sum(linear[np.arange(14), xb.T], axis=0)
        emb_vals = embed[np.arange(14), xb.T]
        emb_vals = np.transpose(emb_vals, (1, 0, 2))
        sum_v = np.sum(emb_vals, axis=1)
        sum_sq_v = np.sum(emb_vals**2, axis=1)
        inter = 0.5 * np.sum(sum_v**2 - sum_sq_v, axis=1)
        logit = lin_out + inter
        pred = (logit > 0).astype(np.int64)
        correct += np.sum(pred == yb)
    return correct / n

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 14
    C = card["classes"]
    assert C == 2
    # Load data
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # Split: last 20% for tuning
    split = int(0.8 * n)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]
    rng = np.random.default_rng(SEED)
    # Determine epochs based on SAMPLES
    n_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / split))
    best_k = None
    best_acc = -1.0
    best_params = None
    for k in K_CANDIDATES:
        # Train on tuning train split
        linear, embed, bias = train_fm(X_train, y_train, k, rng, n_epochs)
        acc = evaluate(X_val, y_val, linear, embed, bias, k)
        if acc > best_acc:
            best_acc = acc
            best_k = k
            best_params = (linear.copy(), embed.copy(), bias)
    print(f"Selected k={best_k} with val acc={best_acc:.4f}", file=sys.stderr)
    # Retrain on full data with best_k
    n_epochs_full = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    rng_full = np.random.default_rng(SEED)  # reset seed for reproducibility
    linear, embed, bias = train_fm(X, y, best_k, rng_full, n_epochs_full)
    # Write weights.bin
    # magic = 0x464D3100 (\"FM1\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\"? but we use 4 int32? Let's follow label-linear: 4 int32 header)
    # We'll use: magic, d, k, C
    magic = 0x464D3100  # "FM1\0" as int32 (little-endian: 0x00,0x31,0x4D,0x46)
    header = struct.pack("<4i", magic, d, best_k, C)
    # linear: (d, 256) float32
    # embed: (d, 256, k) float32
    # bias: float32
    out = header
    out += linear.astype("<f4").tobytes()
    out += embed.astype("<f4").tobytes()
    out += np.array([bias], dtype="<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for binary classification.
 * ./infer weights.bin in.rec N
 * Input record: 14 bytes (d=14). Output record: 1 byte (0 or 1). */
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
    if (nw < 16 || hd[0] != 0x464D3100) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (d != 14 || C != 2 || k <= 0) { fprintf(stderr, "bad header values\n"); return 3; }
    // Expected size: 16 + 4*(d*256 + d*256*k + 1)
    long expected = 16 + 4L * ((long)d * 256 + (long)d * 256 * k + 1);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }
    const float *linear = (const float *)(hd + 4);
    const float *embed = linear + (long)d * 256;
    const float *bias = embed + (long)d * 256 * k;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    // Temporary arrays
    float *sum_v = (float *)malloc(sizeof(float) * k);
    float *sum_sq_v = (float *)malloc(sizeof(float) * k);
    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }
        // Linear part
        float logit = bias[0];
        for (int j = 0; j < d; j++) {
            logit += linear[j * 256 + xi[j]];
        }
        // Interaction part
        for (int kk = 0; kk < k; kk++) {
            sum_v[kk] = 0.0f;
            sum_sq_v[kk] = 0.0f;
        }
        for (int j = 0; j < d; j++) {
            const float *emb = embed + ((long)j * 256 + xi[j]) * k;
            for (int kk = 0; kk < k; kk++) {
                float v = emb[kk];
                sum_v[kk] += v;
                sum_sq_v[kk] += v * v;
            }
        }
        float inter = 0.0f;
        for (int kk = 0; kk < k; kk++) {
            inter += sum_v[kk] * sum_v[kk] - sum_sq_v[kk];
        }
        logit += 0.5f * inter;
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    free(sum_v);
    free(sum_sq_v);
    return 0;
}
```