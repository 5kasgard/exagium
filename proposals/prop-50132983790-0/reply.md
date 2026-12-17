```hypothesis
Family: label-cnn1d – a tiny 1D CNN with byte embeddings (8‑dim), two 3×3 conv layers (16 channels each), global average pooling, and a linear head (~3.3k params). Anomalies are local temporal perturbations; convolutions capture such patterns better than linear models. If dev accuracy does not exceed label‑linear by >0.5 % or inference cost exceeds 2×, the family is not justified.
```

```python
"""label-cnn1d: 1D CNN with byte embeddings for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters (chosen on paper, no tuning split used)
SEED = 1
E = 8            # embedding dimension
C1 = 16          # conv1 output channels
C2 = 16          # conv2 output channels
K = 3            # kernel size
LR = 1e-3
BATCH = 64
EPOCHS = 30
L2 = 1e-5
MAGIC = 0x434E4E31  # 'CNN1'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def he_init(fan_in, fan_out):
    return np.random.uniform(-1, 1, (fan_out, fan_in)) * math.sqrt(6.0 / fan_in)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 64
    C = card["classes"]                 # 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Parameters
    emb = he_init(256, E).astype(np.float32)                     # (256, E)
    w1 = he_init(E, C1 * K).astype(np.float32).reshape(C1, E, K) # (C1, E, K)
    b1 = np.zeros(C1, np.float32)
    w2 = he_init(C1, C2 * K).astype(np.float32).reshape(C2, C1, K) # (C2, C1, K)
    b2 = np.zeros(C2, np.float32)
    w3 = he_init(C2, C).astype(np.float32)                       # (C2, C)
    b3 = np.zeros(C, np.float32)

    params = [emb, w1, b1, w2, b2, w3, b3]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # Helper: forward pass for a batch
    def forward(x_batch):
        # x_batch: (B, d) uint8
        B = x_batch.shape[0]
        # Embedding: (B, d, E)
        x_emb = emb[x_batch]                    # (B, d, E)
        # Conv1 with padding=1 (output length d)
        out1 = np.zeros((B, d, C1), np.float32)
        for i in range(d):
            left = max(0, i - 1)
            right = min(d, i + 2)
            # slice x_emb[:, left:right, :] -> (B, K', E)
            # We'll do a simple loop over kernel positions for clarity
            for c1 in range(C1):
                val = b1[c1]
                for kk in range(K):
                    pos = i - 1 + kk
                    if 0 <= pos < d:
                        val += np.dot(x_emb[:, pos, :], w1[c1, :, kk])
                out1[:, i, c1] = val
        # ReLU
        out1 = np.maximum(out1, 0)
        # Conv2 with padding=1
        out2 = np.zeros((B, d, C2), np.float32)
        for i in range(d):
            for c2 in range(C2):
                val = b2[c2]
                for kk in range(K):
                    pos = i - 1 + kk
                    if 0 <= pos < d:
                        val += np.dot(out1[:, pos, :], w2[c2, :, kk])
                out2[:, i, c2] = val
        out2 = np.maximum(out2, 0)
        # Global average pooling
        gap = out2.mean(axis=1)                 # (B, C2)
        # Linear
        logits = gap @ w3 + b3                  # (B, C)
        return logits, (x_emb, out1, out2, gap)

    # Training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            logits, cache = forward(xb)
            # Softmax + cross-entropy gradient
            max_log = logits.max(axis=1, keepdims=True)
            exp_log = np.exp(logits - max_log)
            probs = exp_log / exp_log.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            probs /= len(yb)                    # (B, C)

            # Backprop
            x_emb, out1, out2, gap = cache
            B = xb.shape[0]

            # Linear grad
            dw3 = gap.T @ probs                 # (C2, C)
            db3 = probs.sum(axis=0)             # (C,)
            dgap = probs @ w3.T                 # (B, C2)

            # Pooling grad
            dout2 = dgap[:, None, :] / d        # (B, 1, C2) -> broadcast to (B, d, C2)

            # ReLU grad for conv2
            dout2[out2 <= 0] = 0

            # Conv2 grad
            dw2 = np.zeros_like(w2)
            db2 = np.zeros_like(b2)
            dout1 = np.zeros_like(out1)
            for i in range(d):
                for c2 in range(C2):
                    db2[c2] += dout2[:, i, c2].sum()
                    for kk in range(K):
                        pos = i - 1 + kk
                        if 0 <= pos < d:
                            dw2[c2, :, kk] += (dout2[:, i, c2][:, None] * out1[:, pos, :]).sum(axis=0)
                            dout1[:, pos, :] += dout2[:, i, c2][:, None] * w2[c2, :, kk]

            # ReLU grad for conv1
            dout1[out1 <= 0] = 0

            # Conv1 grad
            dw1 = np.zeros_like(w1)
            db1 = np.zeros_like(b1)
            demb = np.zeros_like(emb)
            for i in range(d):
                for c1 in range(C1):
                    db1[c1] += dout1[:, i, c1].sum()
                    for kk in range(K):
                        pos = i - 1 + kk
                        if 0 <= pos < d:
                            dw1[c1, :, kk] += (dout1[:, i, c1][:, None] * x_emb[:, pos, :]).sum(axis=0)
                            # embedding grad
                            np.add.at(demb, xb[:, pos], dout1[:, i, c1][:, None] * w1[c1, :, kk])

            # L2 regularization
            for p, dp in zip(params, [demb, dw1, db1, dw2, db2, dw3, db3]):
                dp += L2 * p

            # Adam update
            t += 1
            for i, (p, dp) in enumerate(zip(params, [demb, dw1, db1, dw2, db2, dw3, db3])):
                m[i] = beta1 * m[i] + (1 - beta1) * dp
                v[i] = beta2 * v[i] + (1 - beta2) * (dp * dp)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Save weights
    # Order: emb (256*E), w1 (C1*E*K), b1 (C1), w2 (C2*C1*K), b2 (C2), w3 (C2*C), b3 (C)
    total_floats = 256*E + C1*E*K + C1 + C2*C1*K + C2 + C2*C + C
    expected_size = 4 * 6 + 4 * total_floats  # magic, d, E, C1, C2, K, C + floats
    buf = struct.pack("<7i", MAGIC, d, E, C1, C2, K, C)
    for p in params:
        buf += p.astype("<f4").tobytes()
    if len(buf) != expected_size:
        sys.stderr.write(f"Weight size mismatch: {len(buf)} vs {expected_size}\n")
        sys.exit(1)
    open(sys.argv[4], "wb").write(buf)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1). */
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
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 28 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], C1 = hd[3], C2 = hd[4], K = hd[5], C = hd[6];
    if (d != 64 || C != 2 || K != 3) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected_floats = 256L*E + C1*E*K + C1 + C2*C1*K + C2 + C2*C + C;
    if (nw != 28 + 4*expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 7);
    const float *emb = p; p += 256*E;
    const float *w1 = p; p += C1*E*K;
    const float *b1 = p; p += C1;
    const float *w2 = p; p += C2*C1*K;
    const float *b2 = p; p += C2;
    const float *w3 = p; p += C2*C;
    const float *b3 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Buffers (max sizes)
    float x_emb[64][8];          // d x E
    float out1[64][16];          // d x C1
    float out2[64][16];          // d x C2
    float gap[16];               // C2
    float logits[2];             // C

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding
        for (int t = 0; t < d; t++) {
            const float *e = emb + xi[t] * E;
            for (int j = 0; j < E; j++) x_emb[t][j] = e[j];
        }

        // Conv1
        for (int t = 0; t < d; t++) {
            for (int c1 = 0; c1 < C1; c1++) {
                float val = b1[c1];
                for (int kk = 0; kk < K; kk++) {
                    int pos = t - 1 + kk;
                    if (pos >= 0 && pos < d) {
                        const float *w = w1 + (c1 * E + 0) * K + kk; // w1[c1, :, kk]
                        for (int j = 0; j < E; j++) val += x_emb[pos][j] * w[j * K];
                    }
                }
                out1[t][c1] = val > 0 ? val : 0; // ReLU
            }
        }

        // Conv2
        for (int t = 0; t < d; t++) {
            for (int c2 = 0; c2 < C2; c2++) {
                float val = b2[c2];
                for (int kk = 0; kk < K; kk++) {
                    int pos = t - 1 + kk;
                    if (pos >= 0 && pos < d) {
                        const float *w = w2 + (c2 * C1 + 0) * K + kk; // w2[c2, :, kk]
                        for (int c1 = 0; c1 < C1; c1++) val += out1[pos][c1] * w[c1 * K];
                    }
                }
                out2[t][c2] = val > 0 ? val : 0; // ReLU
            }
        }

        // Global average pooling
        for (int c2 = 0; c2 < C2; c2++) {
            float sum = 0;
            for (int t = 0; t < d; t++) sum += out2[t][c2];
            gap[c2] = sum / d;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float val = b3[c];
            for (int c2 = 0; c2 < C2; c2++) val += gap[c2] * w3[c2 * C + c];
            logits[c] = val;
        }

        // Argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```