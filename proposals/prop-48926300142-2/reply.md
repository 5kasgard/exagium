```hypothesis
We propose a Factorization Machine (family "label-fm") with field-aware embeddings of dimension 8. FMs capture pairwise feature interactions via low-rank factorization, which is highly effective for tabular data like Adult. It should beat label-linear (0.8524) and approach label-gbdt (0.8664) with inference cost similar to label-linear. If dev accuracy ≤0.8524, the hypothesis fails.
```

```python
"""Factorization Machine for tabular label tasks: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Each of d byte columns gets an embedding vector per class; pairwise interactions
are modeled via dot products. Adam lr=1e-2, L2=1e-4, batch=256, epochs=min(100, ceil(600000/n))."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-2
L2 = 1e-4
BATCH = 256
SAMPLES = 600000
MAX_EPOCHS = 100
EMBEDDING_DIM = 8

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
    k = EMBEDDING_DIM
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    biases = np.zeros(C, dtype=np.float32)
    linear_weights = np.zeros((C, d, 256), dtype=np.float32)
    # Embeddings: (C, d, 256, k)
    embeddings = (rng.uniform(-1, 1, (C, d, 256, k)) * math.sqrt(6.0 / k)).astype(np.float32)

    param_arrays = [biases, linear_weights, embeddings]
    ms = [np.zeros_like(p) for p in param_arrays]
    vs = [np.zeros_like(p) for p in param_arrays]

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb = X[idx]
            yb = y[idx]
            B = len(idx)

            # Forward pass: compute scores (B, C)
            scores = np.zeros((B, C), dtype=np.float32)
            emb_batch = []  # list per class of list per field of (B, k)
            sum_emb_per_class = []  # (C, B, k)
            sum_sq_per_class = []   # (C, B)

            for c in range(C):
                # Linear part
                lin = biases[c] + np.sum([linear_weights[c, f, Xb[:, f]] for f in range(d)], axis=0)
                # Interaction part via factorized form
                sum_emb = np.zeros((B, k), dtype=np.float32)
                sum_sq = np.zeros(B, dtype=np.float32)
                emb_f_list = []
                for f in range(d):
                    emb_f = embeddings[c, f, Xb[:, f], :]  # (B, k)
                    emb_f_list.append(emb_f)
                    sum_emb += emb_f
                    sum_sq += np.sum(emb_f * emb_f, axis=1)
                emb_batch.append(emb_f_list)
                sum_emb_per_class.append(sum_emb)
                sum_sq_per_class.append(sum_sq)
                interaction = 0.5 * (np.sum(sum_emb * sum_emb, axis=1) - sum_sq)
                scores[:, c] = lin + interaction

            # Softmax and loss gradient
            scores_max = scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores - scores_max)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            dL_dscores = probs
            dL_dscores[np.arange(B), yb] -= 1.0
            dL_dscores /= B  # average over batch

            # Backward: compute gradients
            grads = [np.zeros_like(p) for p in param_arrays]
            # Biases gradient
            grads[0] += dL_dscores.sum(axis=0)  # (C,)

            # Linear weights and embeddings gradients
            for c in range(C):
                grad_scores_c = dL_dscores[:, c]  # (B,)
                # Linear weights
                for f in range(d):
                    cats = Xb[:, f]
                    grad_lin = np.bincount(cats, weights=grad_scores_c, minlength=256)
                    grads[1][c, f] += grad_lin
                # Embeddings
                sum_emb = sum_emb_per_class[c]  # (B, k)
                emb_f_list = emb_batch[c]
                for f in range(d):
                    emb_f = emb_f_list[f]  # (B, k)
                    grad_emb_f = grad_scores_c[:, None] * (sum_emb - emb_f)  # (B, k)
                    cats = Xb[:, f]
                    np.add.at(grads[2][c, f], cats, grad_emb_f)

            # Add L2 regularization (skip biases)
            grads[1] += L2 * linear_weights
            grads[2] += L2 * embeddings

            # Adam update
            t += 1
            for i, (p, g, m, v) in enumerate(zip(param_arrays, grads, ms, vs)):
                m *= 0.9
                m += 0.1 * g
                v *= 0.999
                v += 0.001 * g * g
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    magic = 0x464D4C31  # 'FML1'
    header = struct.pack("<4i", magic, d, k, C)
    out = header
    out += biases.astype("<f4").tobytes()
    out += linear_weights.astype("<f4").tobytes()
    out += embeddings.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class. */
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
    int d = hd[1], k = hd[2], C = hd[3];
    if (C < 1 || C > 256 || k < 1 || k > 32) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * (C + (long)C * d * 256 + (long)C * d * 256 * k);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *biases = (const float *)(hd + 4);
    const float *linear = biases + C;
    const float *emb = linear + (long)C * d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }

        float scores[256]; // C <= 256
        for (int c = 0; c < C; c++) {
            float score = biases[c];
            // Linear part
            for (int f = 0; f < d; f++) {
                score += linear[((long)c * d + f) * 256 + xi[f]];
            }
            // Interaction part via factorized form
            float sum_emb[32]; // k <= 32
            float sum_sq = 0.0f;
            for (int j = 0; j < k; j++) sum_emb[j] = 0.0f;
            for (int f = 0; f < d; f++) {
                const float *emb_f = emb + (((long)c * d + f) * 256 + xi[f]) * k;
                for (int j = 0; j < k; j++) {
                    float v = emb_f[j];
                    sum_emb[j] += v;
                    sum_sq += v * v;
                }
            }
            float dot_sum = 0.0f;
            for (int j = 0; j < k; j++) dot_sum += sum_emb[j] * sum_emb[j];
            score += 0.5f * (dot_sum - sum_sq);
            scores[c] = score;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```