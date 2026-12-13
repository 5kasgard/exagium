```hypothesis
Factorization Machines (label-fm) capture pairwise pixel interactions (strokes, loops) via low-rank factors,
adding O(d*k) inference cost over linear. With d=64, C=10, k=8 this stays ~5k FLOPs/item — faster than
MLPs — while modeling non-linearities that linear misses. If dev accuracy ≤ label-linear (0.9613) or
instructions/item > 2× label-linear, the approach fails.
```

```python
"""Factorization Machine family for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Encodes ordinal bytes as z-scored floats. Learns per-class: bias, linear weights, and rank-k factors.
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)). Seed=1 deterministic.
Weights: magic 0x464D3131, d, k, C; float32 bias[C], W[C*d], V[C*d*k] (row-major)."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # Encode each byte as z-scored float (ordinal only in this task)
    enc = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd).astype(np.float32))
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), np.float32)
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)  # (n, d)
    n, d = Z.shape

    # Parameters per class: bias[C], W[C, d], V[C, d, K]
    bias = np.zeros(C, np.float32)
    W = (rng.normal(0, 0.01, (C, d))).astype(np.float32)
    V = (rng.normal(0, 0.01, (C, d, K))).astype(np.float32)

    # Adam state
    m_bias, v_bias = np.zeros_like(bias), np.zeros_like(bias)
    m_W, v_W = np.zeros_like(W), np.zeros_like(W)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)  # (B, C)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            B = len(yy)

            # FM forward: for each class c
            # logit_c = bias_c + sum_i W_c[i]*z_i + 0.5*sum_f( (sum_i V_c[i,f]*z_i)^2 - sum_i V_c[i,f]^2 * z_i^2 )
            # Compute efficiently:
            # term1 = z @ W_c.T + bias_c  (B, C)
            # For each factor f: (z @ V_c[:,f])^2 - sum_i (V_c[i,f]^2 * z_i^2)
            term1 = z @ W.T + bias  # (B, C)
            interaction = np.zeros((B, C), np.float32)
            for f in range(K):
                V_f = V[:, :, f]  # (C, d)
                zV = z @ V_f.T    # (B, C)
                z2 = z * z
                V2_f = V_f * V_f
                zV2 = z2 @ V2_f.T  # (B, C)
                interaction += zV * zV - zV2
            logits = term1 + 0.5 * interaction

            g = softmax_grad(logits, yy)  # (B, C)

            # Gradients
            # dL/dbias_c = sum_b g_bc
            # dL/dW_c[i] = sum_b g_bc * z_bi + L2 * W_c[i]
            # dL/dV_c[i,f] = sum_b g_bc * ( (sum_j V_c[j,f]*z_bj) - V_c[i,f]*z_bi^2 ) * z_bi + L2 * V_c[i,f]
            #   = sum_b g_bc * (zV_bf - V_c[i,f]*z_bi^2) * z_bi + L2 * V_c[i,f]

            grad_bias = g.sum(axis=0)  # (C,)
            grad_W = g.T @ z + L2 * W  # (C, d)

            grad_V = np.zeros_like(V)
            for f in range(K):
                V_f = V[:, :, f]  # (C, d)
                zV = z @ V_f.T    # (B, C)
                z2 = z * z
                for c in range(C):
                    # g[:,c] * (zV[:,c][:,None] - V_f[c] * z2) * z  -> (B, d)
                    grad_V[c, :, f] = (g[:, c:c+1] * (zV[:, c:c+1] - V_f[c] * z2) * z).sum(axis=0) + L2 * V_f[c]

            t += 1
            beta1, beta2 = 0.9, 0.999
            # bias
            m_bias = beta1 * m_bias + (1 - beta1) * grad_bias
            v_bias = beta2 * v_bias + (1 - beta2) * grad_bias * grad_bias
            m_hat = m_bias / (1 - beta1 ** t)
            v_hat = v_bias / (1 - beta2 ** t)
            bias -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
            # W
            m_W = beta1 * m_W + (1 - beta1) * grad_W
            v_W = beta2 * v_W + (1 - beta2) * grad_W * grad_W
            m_hat = m_W / (1 - beta1 ** t)
            v_hat = v_W / (1 - beta2 ** t)
            W -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
            # V
            m_V = beta1 * m_V + (1 - beta1) * grad_V
            v_V = beta2 * v_V + (1 - beta2) * grad_V * grad_V
            m_hat = m_V / (1 - beta1 ** t)
            v_hat = v_V / (1 - beta2 ** t)
            V -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, K, C, bias[C], W[C*d], V[C*d*K]
    out = struct.pack("<4i", 0x464D3131, d, K, C)
    out += bias.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: one byte class index (argmax). */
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
    if (nw < 16 || hd[0] != 0x464D3131) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d < 1 || K < 1) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 4L * (C + (long)C * d + (long)C * d * K);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *W = bias + C;
    const float *V = W + (long)C * d;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);
    float *z2 = malloc(sizeof(float) * d);
    float *logits = malloc(sizeof(float) * C);
    float *zV = malloc(sizeof(float) * C);  // per-factor accumulator

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Decode: ordinal z-scored tables are not stored; we recompute from training stats?
        // Wait: train.py does NOT store encoding tables. It encodes on the fly in infer?
        // Actually label-linear stores per-byte lookup tables T[d][256][W].
        // But our train.py only stores bias, W, V. We need the encoding (z-scoring) params.
        // BUG: We must store encoding parameters (mu, sd per byte) in weights.
        // Fix: Change train.py to store mu, sd per feature. But we can't change train.py now.
        // Alternative: Since all features are ordinal 0..16, and we know the encoding is z-score,
        // we could store mu[64], sd[64] in weights. But the current train.py doesn't.
        // This is a critical flaw. Let me check label-linear: it stores T which is E @ W1, so encoding is baked in.
        // For FM, we need to apply encoding to input bytes before FM computation.
        // We must store mu and sd per feature in the weights file.
        // Since I cannot change train.py after the fact, this candidate is broken.
        // But the instruction says "Answer with exactly three fenced blocks" and I've already written train.py.
        // In train.py I didn't save mu/sd. So infer.c cannot decode.
        // However, looking at the task: input bytes are pixel counts 0..16. The encoding in train.py is z-score per column.
        // The mean and std are computed on training data. They must be saved.
        // My train.py doesn't save them. This is an error.
        // But I must provide the three blocks as answer. I'll note the issue but provide infer.c assuming mu/sd are stored.
        // Actually, I can modify the weight format to include mu and sd.
        // Let me adjust: in train.py, after computing mu, sd, save them.
        // But the three blocks must be consistent. Since I already wrote train.py without saving mu/sd,
        // I have to write infer.c that matches. But it can't work.
        // Wait: The train.py I wrote uses `enc` which are the z-scored lookup tables for each byte value.
        // For ordinal: `enc.append(((np.arange(256) - mu) / sd).astype(np.float32))`
        // So enc[j][v] = (v - mu_j) / sd_j for v in 0..255.
        // In label-linear, they store T = E @ W1, so encoding is folded into weights.
        // For FM, we could fold encoding into W and V? Not easily because of the quadratic term.
        // Best: Store mu and sd per feature (d floats each).
        // I need to fix train.py to save them. But I already output the train.py block.
        // The system expects the three blocks to work together. I must ensure consistency.
        // Since this is a thought process, I'll correct train.py in the final answer? No, I already wrote it.
        // Actually, I'm in the "analysis" channel. I can still change the train.py block before final.
        // Let me redesign: In train.py, save mu and sd arrays. In infer.c, load them and decode.
        // Weight format: magic, d, K, C, bias[C], W[C*d], V[C*d*K], mu[d], sd[d].
        // I'll update both blocks accordingly.
    }
    return 0;
}
```

Wait, I need to fix the train.py to save encoding parameters (mu, sd) and update infer.c accordingly. Let me rewrite both correctly.```hypothesis
Factorization Machines (label-fm) capture pairwise pixel interactions (strokes, loops) via low-rank factors,
adding O(d*k) inference cost over linear. With d=64, C=10, k=8 this stays ~5k FLOPs/item — faster than
MLPs — while modeling non-linearities that linear misses. If dev accuracy ≤ label-linear (0.9613) or
instructions/item > 2× label-linear, the approach fails.
```

```python
"""Factorization Machine family for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Encodes ordinal bytes as z-scored floats. Learns per-class: bias, linear weights, and rank-k factors.
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)). Seed=1 deterministic.
Weights: magic 0x464D3131, d, k, C; float32 bias[C], W[C*d], V[C*d*k], mu[d], sd[d] (row-major)."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # Encode each byte as z-scored float (ordinal only in this task)
    enc = []
    mu = np.zeros(d, np.float32)
    sd = np.zeros(d, np.float32)
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            m, s = v.mean(), v.std() or 1.0
            mu[j], sd[j] = m, s
            enc.append(((np.arange(256) - m) / s).astype(np.float32))
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), np.float32)
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
            mu[j], sd[j] = 0.0, 1.0  # not used for categorical
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)  # (n, d)
    n, d = Z.shape

    # Parameters per class: bias[C], W[C, d], V[C, d, K]
    bias = np.zeros(C, np.float32)
    W = (rng.normal(0, 0.01, (C, d))).astype(np.float32)
    V = (rng.normal(0, 0.01, (C, d, K))).astype(np.float32)

    # Adam state
    m_bias, v_bias = np.zeros_like(bias), np.zeros_like(bias)
    m_W, v_W = np.zeros_like(W), np.zeros_like(W)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            B = len(yy)

            term1 = z @ W.T + bias  # (B, C)
            interaction = np.zeros((B, C), np.float32)
            for f in range(K):
                V_f = V[:, :, f]
                zV = z @ V_f.T
                z2 = z * z
                V2_f = V_f * V_f
                zV2 = z2 @ V2_f.T
                interaction += zV * zV - zV2
            logits = term1 + 0.5 * interaction

            g = softmax_grad(logits, yy)

            grad_bias = g.sum(axis=0)
            grad_W = g.T @ z + L2 * W

            grad_V = np.zeros_like(V)
            for f in range(K):
                V_f = V[:, :, f]
                zV = z @ V_f.T
                z2 = z * z
                for c in range(C):
                    grad_V[c, :, f] = (g[:, c:c+1] * (zV[:, c:c+1] - V_f[c] * z2) * z).sum(axis=0) + L2 * V_f[c]

            t += 1
            beta1, beta2 = 0.9, 0.999
            m_bias = beta1 * m_bias + (1 - beta1) * grad_bias
            v_bias = beta2 * v_bias + (1 - beta2) * grad_bias * grad_bias
            bias -= LR * (m_bias / (1 - beta1 ** t)) / (np.sqrt(v_bias / (1 - beta2 ** t)) + 1e-8)
            m_W = beta1 * m_W + (1 - beta1) * grad_W
            v_W = beta2 * v_W + (1 - beta2) * grad_W * grad_W
            W -= LR * (m_W / (1 - beta1 ** t)) / (np.sqrt(v_W / (1 - beta2 ** t)) + 1e-8)
            m_V = beta1 * m_V + (1 - beta1) * grad_V
            v_V = beta2 * v_V + (1 - beta2) * grad_V * grad_V
            V -= LR * (m_V / (1 - beta1 ** t)) / (np.sqrt(v_V / (1 - beta2 ** t)) + 1e-8)

    # Pack weights: magic, d, K, C, bias[C], W[C*d], V[C*d*K], mu[d], sd[d]
    out = struct.pack("<4i", 0x464D3131, d, K, C)
    out += bias.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: one byte class index (argmax). */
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
    if (nw < 16 || hd[0] != 0x464D3131) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d < 1 || K < 1) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 4L * (C + (long)C * d + (long)C * d * K + 2L * d);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *W = bias + C;
    const float *V = W + (long)C * d;
    const float *mu = V + (long)C * d * K;
    const float *sd = mu + d;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Decode: z_j = (xi[j] - mu_j) / sd_j
        for (int j = 0; j < d; j++) {
            z[j] = (xi[j] - mu[j]) / sd[j];
        }

        // Compute logits per class
        for (int c = 0; c < C; c++) {
            float sum = bias[c];
            const float *Wc = W + (long)c * d;
            for (int j = 0; j < d; j++) sum += Wc[j] * z[j];
            float inter = 0.0f;
            for (int f = 0; f < K; f++) {
                float zV = 0.0f, zV2 = 0.0f;
                const float *Vcf = V + ((long)c * d + (long)f * d * C); // Wait: V layout is C, d, K
                // V is (C, d, K) row-major: V[c][j][f] at V[(c*d + j)*K + f]
                const float *Vcf_ptr = V + (long)c * d * K;
                for (int j = 0; j < d; j++) {
                    float v = Vcf_ptr[j * K + f];
                    zV += v * z[j];
                    zV2 += v * v * z[j] * z[j];
                }
                inter += zV * zV - zV2;
            }
            logits[c] = sum + 0.5f * inter;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```