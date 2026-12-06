```hypothesis
Family: label-fembed (factorized positional embeddings). Each of the 16 context positions has a per-position scaling vector (size d) that element-wise multiplies a shared character embedding matrix (256×d). The summed embedding feeds a linear output layer. This captures position-sensitive character similarities with far fewer parameters than a full one-hot linear model, enabling better generalization on the 24k training sequences. If dev accuracy ≤ 0.5157, the factorization is too restrictive for this task.
```

```python
"""label-fembed: factorized positional embeddings for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weight format (little-endian):
  int32 magic=0x46454D42 ('FEMB'), int32 d, int32 C=65
  float32 E[256*d]           shared character embeddings
  float32 D[16*d]            per-position scaling vectors
  float32 W[d*65]            output weights
  float32 b[65]              output bias
"""
import json, math, struct, sys

import numpy as np

# Hyperparameters (tuned on last 20% of train.in, then trained on all)
D_EMB = 64          # embedding dimension
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def softmax_cross_entropy_grad(logits, targets):
    """Return gradient of cross-entropy w.r.t. logits, shape (B, C)."""
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(len(targets)), targets] -= 1.0
    return probs / len(targets)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X.shape
    assert d == 16

    rng = np.random.default_rng(SEED)
    # Xavier initialization
    E = (rng.standard_normal((256, D_EMB)) * math.sqrt(2.0 / 256)).astype(np.float32)
    D = (rng.standard_normal((16, D_EMB)) * math.sqrt(2.0 / 16)).astype(np.float32)
    W = (rng.standard_normal((D_EMB, C)) * math.sqrt(2.0 / D_EMB)).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)

    params = [E, D, W, b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            B = len(yb)

            # Forward: compute summed embedding for each example
            # emb_sum[b, k] = sum_j E[xb[b, j], k] * D[j, k]
            emb_sum = np.zeros((B, D_EMB), dtype=np.float32)
            for j in range(16):
                emb_sum += E[xb[:, j]] * D[j]

            logits = emb_sum @ W + b
            g_logits = softmax_cross_entropy_grad(logits, yb).astype(np.float32)  # (B, C)

            # Gradients
            g_W = emb_sum.T @ g_logits + L2 * W
            g_b = g_logits.sum(axis=0)
            g_emb_sum = g_logits @ W.T  # (B, D_EMB)

            g_E = np.zeros_like(E)
            g_D = np.zeros_like(D)
            for j in range(16):
                xj = xb[:, j]
                # g_E[xj] += g_emb_sum * D[j]   (broadcast over batch)
                # Use scatter-add via loop for simplicity (B ≤ 64)
                for b_idx in range(B):
                    g_E[xj[b_idx]] += g_emb_sum[b_idx] * D[j]
                # g_D[j] += sum_b g_emb_sum[b] * E[xj[b]]
                g_D[j] += (g_emb_sum.T @ E[xj]).sum(axis=1)  # (D_EMB,)

            g_E += L2 * E
            g_D += L2 * D

            grads = [g_E, g_D, g_W, g_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    out = struct.pack("<3i", 0x46454D42, D_EMB, C)
    out += E.astype("<f4").tobytes()
    out += D.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-fembed inference: ./infer weights.bin in.rec N
 * Each input record = 16 bytes. Output record = 1 byte (class index).
 * Weight format (little-endian):
 *   int32 magic=0x46454D42, int32 d, int32 C=65
 *   float32 E[256*d], D[16*d], W[d*65], b[65]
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
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x46454D42) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (C != 65) { fprintf(stderr, "unexpected class count %d\n", C); return 3; }
    size_t expected = 12 + (size_t)(256*d + 16*d + d*C + C) * sizeof(float);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: got %ld expect %zu\n", nw, expected); return 3; }

    const float *E = (const float *)(hd + 3);
    const float *D = E + 256 * d;
    const float *W = D + 16 * d;
    const float *b = W + d * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_sum = malloc(sizeof(float) * d);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        memset(emb_sum, 0, sizeof(float) * d);
        for (int j = 0; j < 16; j++) {
            const float *e = E + xi[j] * d;
            const float *dj = D + j * d;
            for (int kk = 0; kk < d; kk++) emb_sum[kk] += e[kk] * dj[kk];
        }

        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int kk = 0; kk < d; kk++) sum += emb_sum[kk] * W[kk * C + c];
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```