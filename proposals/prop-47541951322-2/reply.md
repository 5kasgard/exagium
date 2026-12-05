```hypothesis
Family: label-fm (Factorization Machine). FM models pairwise feature interactions via low-rank factorization, known to excel on tabular data like Adult. With K=8 latent factors per class, it adds ~140 KB weights and O(d·K·C) ≈ 224 ops/item inference, targeting >0.855 dev accuracy (beating label-linear's 0.8524) at <2000 Ir/item (5× linear). Fails if dev accuracy ≤ 0.8524 or Ir/item > 2000.
```

```python
"""Factorization Machine for tabular label tasks: ./train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy. Encodes each of d=14 bytes as 256 categories.
Model per class c: bias_c + sum_j W[j][x_j][c] + 0.5*sum_f((sum_j V[j][x_j][f][c])^2 - sum_j V[j][x_j][f][c]^2).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)). K=8 factors.
Weights: int32 magic 0x464D3130, d, K, C; float32 bias[C], linear[d*256*C], embed[d*256*K*C]."""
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
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Parameters: bias[C], linear[d,256,C], embed[d,256,K,C]
    bias = np.zeros(C, np.float32)
    linear = np.zeros((d, 256, C), np.float32)
    embed = (rng.normal(0, 0.01, (d, 256, K, C))).astype(np.float32)

    params = [bias, linear, embed]
    # Adam state: m, v for each param array
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    def forward(z, yy=None):
        # z: (batch, d) uint8
        b = z.shape[0]
        scores = np.tile(bias, (b, 1))  # (b, C)
        # Linear term
        for j in range(d):
            scores += linear[j, z[:, j], :]  # (b, C)
        # Interaction term
        for c in range(C):
            for f in range(K):
                sum_f = 0.0
                sum_sq_f = 0.0
                for j in range(d):
                    v = embed[j, z[:, j], f, c]
                    sum_f += v
                    sum_sq_f += v * v
                scores[:, c] += 0.5 * (sum_f * sum_f - sum_sq_f)
        if yy is not None:
            return softmax_grad(scores, yy)
        return scores

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = X[idx], y[idx]
            b = z.shape[0]

            # Compute gradients
            # We'll compute gradients manually for efficiency
            # Forward pass to get probs and grads wrt scores
            scores = np.tile(bias, (b, 1))
            for j in range(d):
                scores += linear[j, z[:, j], :]
            inter = np.zeros((b, C, K), np.float32)
            for c in range(C):
                for f in range(K):
                    sum_f = np.zeros(b, np.float32)
                    sum_sq_f = np.zeros(b, np.float32)
                    for j in range(d):
                        v = embed[j, z[:, j], f, c]
                        sum_f += v
                        sum_sq_f += v * v
                    inter[:, c, f] = 0.5 * (sum_f * sum_f - sum_sq_f)
                    scores[:, c] += inter[:, c, f]

            # Softmax gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp = np.exp(scores)
            probs = exp / exp.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            grad_scores = (probs / b).astype(np.float32)  # (b, C)

            # Gradients
            g_bias = grad_scores.sum(axis=0)  # (C,)
            g_linear = np.zeros_like(linear)
            g_embed = np.zeros_like(embed)

            # Linear gradients
            for j in range(d):
                # For each sample, add grad_scores to linear[j, z[:,j], :]
                for i in range(b):
                    g_linear[j, z[i, j], :] += grad_scores[i, :]

            # Embedding gradients
            # d(inter)/dV = (sum_f - v) * grad_scores for each f,c
            for c in range(C):
                for f in range(K):
                    for j in range(d):
                        # sum_f for this j,f,c across batch
                        sum_f_batch = np.zeros(b, np.float32)
                        for jj in range(d):
                            sum_f_batch += embed[jj, z[:, jj], f, c]
                        # grad = (sum_f_batch - embed[j, z[:,j], f, c]) * grad_scores[:, c]
                        grad = (sum_f_batch - embed[j, z[:, j], f, c]) * grad_scores[:, c]
                        for i in range(b):
                            g_embed[j, z[i, j], f, c] += grad[i]

            # L2 regularization
            g_bias += L2 * bias
            g_linear += L2 * linear
            g_embed += L2 * embed

            grads = [g_bias, g_linear, g_embed]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    out = struct.pack("<4i", 0x464D3130, d, K, C)
    out += bias.astype("<f4").tobytes()
    out += linear.astype("<f4").tobytes()
    out += embed.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class (argmax).
 * Weights: magic 0x464D3130, d, K, C; float32 bias[C], linear[d*256*C], embed[d*256*K*C]. */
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
    if (nw < 16 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }
    size_t lin_sz = (size_t)d * 256 * C;
    size_t emb_sz = (size_t)d * 256 * K * C;
    if (nw != 16 + 4L * (C + lin_sz + emb_sz)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *bias = (const float *)(hd + 4);
    const float *linear = bias + C;
    const float *embed = linear + lin_sz;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float scores[256];  // C <= 256
        for (int c = 0; c < C; c++) scores[c] = bias[c];
        // Linear term
        for (int j = 0; j < d; j++) {
            const float *w = linear + ((size_t)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) scores[c] += w[c];
        }
        // Interaction term
        for (int c = 0; c < C; c++) {
            for (int f = 0; f < K; f++) {
                float sum_f = 0.0f, sum_sq_f = 0.0f;
                for (int j = 0; j < d; j++) {
                    float v = embed[((size_t)j * 256 + xi[j]) * K * C + f * C + c];
                    sum_f += v;
                    sum_sq_f += v * v;
                }
                scores[c] += 0.5f * (sum_f * sum_f - sum_sq_f);
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```