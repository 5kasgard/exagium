```hypothesis
We propose a Factorization Machine (FM) with a low-rank interaction layer (family `label-fm`).
FMs capture pairwise feature interactions via the sum-of-embeddings trick, which is crucial for tabular data with mixed categorical/ordinal features. The model should beat linear models by modeling interactions, while remaining fast due to O(d·k) inference (d=14, k=8). If dev accuracy does not exceed label-linear (0.8524) or inference cost is significantly higher, the approach fails.
```

```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy.
Exported weights: magic 0x464D4C31, d, k, C; float32 linear_w[d][256][C], emb[d][256][k],
inter_w[k][C], linear_b[C], inter_b[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
K = 8            # latent dimension
SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100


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
    d = X.shape[1]
    C = card["classes"]
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Parameters
    linear_w = rng.normal(0, 0.01, (d, 256, C)).astype(np.float32)
    emb = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)
    inter_w = rng.normal(0, 0.01, (K, C)).astype(np.float32)
    linear_b = np.zeros(C, np.float32)
    inter_b = np.zeros(C, np.float32)

    params = [linear_w, emb, inter_w, linear_b, inter_b]
    # Adam state: (m, v) for each param
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (batch, d)
            yb = y[idx]          # (batch,)
            bsz = len(yb)

            # ---- Forward ----
            # Linear part: (batch, C)
            linear_logits = linear_b.copy()
            for j in range(d):
                linear_logits += linear_w[j, xb[:, j], :]

            # Embedding sums: (batch, K)
            emb_sum = np.zeros((bsz, K), np.float32)
            emb_sq_sum = np.zeros((bsz, K), np.float32)
            for j in range(d):
                e = emb[j, xb[:, j], :]          # (batch, K)
                emb_sum += e
                emb_sq_sum += e * e

            interaction = 0.5 * (emb_sum * emb_sum - emb_sq_sum)   # (batch, K)
            inter_logits = interaction @ inter_w + inter_b         # (batch, C)

            logits = linear_logits + inter_logits                  # (batch, C)

            # Softmax cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yb] -= 1.0
            grad_logits = probs / bsz                               # (batch, C)

            # ---- Backward ----
            # Gradients for linear_b and inter_b
            grad_linear_b = grad_logits.sum(axis=0)
            grad_inter_b = grad_logits.sum(axis=0)

            # Gradient for inter_w
            grad_inter_w = interaction.T @ grad_logits              # (K, C)

            # Gradients for embeddings and linear_w
            grad_emb = np.zeros_like(emb)
            grad_linear_w = np.zeros_like(linear_w)

            # dL/dinteraction = grad_logits @ inter_w.T  (batch, K)
            grad_interaction = grad_logits @ inter_w.T
            # dL/demb_sum = grad_interaction * emb_sum
            grad_emb_sum = grad_interaction * emb_sum
            # dL/demb_sq_sum = -0.5 * grad_interaction
            grad_emb_sq_sum = -0.5 * grad_interaction

            for j in range(d):
                # Linear weight gradient
                # For each example, add grad_logits to its feature value
                np.add.at(grad_linear_w[j], xb[:, j], grad_logits)

                # Embedding gradient
                # dL/demb_j = grad_emb_sum + 2 * emb_j * grad_emb_sq_sum
                e = emb[j, xb[:, j], :]          # (batch, K)
                g = grad_emb_sum + 2.0 * e * grad_emb_sq_sum
                np.add.at(grad_emb[j], xb[:, j], g)

            grads = [grad_linear_w, grad_emb, grad_inter_w, grad_linear_b, grad_inter_b]

            # ---- Adam update ----
            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8
            for i, (p, gr) in enumerate(zip(params, grads)):
                # L2 regularization on weights (not biases)
                if i < 3:  # linear_w, emb, inter_w
                    gr = gr + L2 * p
                m, v = state[i]
                m *= beta1; m += (1 - beta1) * gr
                v *= beta2; v += (1 - beta2) * gr * gr
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # ---- Export weights ----
    # Order: linear_w[d][256][C], emb[d][256][K], inter_w[K][C], linear_b[C], inter_b[C]
    out = struct.pack("<4i", 0x464D4C31, d, K, C)
    out += linear_w.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
    out += inter_w.astype("<f4").tobytes()
    out += linear_b.astype("<f4").tobytes()
    out += inter_b.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }
    long expected = 16L
        + 4L * d * 256 * C          // linear_w
        + 4L * d * 256 * K          // emb
        + 4L * K * C                // inter_w
        + 4L * C                    // linear_b
        + 4L * C;                   // inter_b
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *linear_w = p; p += (long)d * 256 * C;
    const float *emb = p; p += (long)d * 256 * K;
    const float *inter_w = p; p += (long)K * C;
    const float *linear_b = p; p += C;
    const float *inter_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *logits = malloc(C * sizeof(float));
    float *emb_sum = malloc(K * sizeof(float));
    float *emb_sq_sum = malloc(K * sizeof(float));
    float *interaction = malloc(K * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Linear part
        for (int c = 0; c < C; c++) logits[c] = linear_b[c];
        for (int j = 0; j < d; j++) {
            const float *w = linear_w + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) logits[c] += w[c];
        }

        // Embedding sums
        for (int u = 0; u < K; u++) { emb_sum[u] = 0.0f; emb_sq_sum[u] = 0.0f; }
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * K;
            for (int u = 0; u < K; u++) {
                float v = e[u];
                emb_sum[u] += v;
                emb_sq_sum[u] += v * v;
            }
        }

        // Interaction
        for (int u = 0; u < K; u++) {
            interaction[u] = 0.5f * (emb_sum[u] * emb_sum[u] - emb_sq_sum[u]);
        }

        // Interaction logits
        for (int c = 0; c < C; c++) {
            float sum = inter_b[c];
            for (int u = 0; u < K; u++) sum += interaction[u] * inter_w[(long)u * C + c];
            logits[c] += sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(logits); free(emb_sum); free(emb_sq_sum); free(interaction);
    return 0;
}
```