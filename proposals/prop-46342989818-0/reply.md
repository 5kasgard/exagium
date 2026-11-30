```hypothesis
Family: label-fm (factorization machine with shared embeddings per feature value).
Why: Adult has strong pairwise interactions (e.g., education × occupation, marital-status × sex). A linear model misses these; a full MLP adds cost. An FM with k=8 adds only 14*256*8 ≈ 29k float parameters, captures all pairwise interactions in O(d·k) time, and stays CPU-cheap. If dev accuracy ≤ 0.8524 (label-linear) the hypothesis fails.
```

```python
"""label-fm: Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Encoding: each of the d=14 bytes is a categorical feature (0..255). We learn per-class
bias, per-class per-feature linear weights, and per-class per-feature per-value
embeddings of dimension K. Logit for class c:
  bias[c] + sum_j w[c][j][x_j] + 0.5 * ( (sum_j E[c][j][x_j])^2 - sum_j E[c][j][x_j]^2 ).sum()
Exported binary format (little-endian):
  int32 magic=0x464D3132, int32 d, int32 K, int32 C
  float32 bias[C]
  float32 w[C][d][256]
  float32 E[C][d][256][K]   (flattened in that order)
"""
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
    # Parameters
    bias = np.zeros(C, np.float32)
    w = np.zeros((C, d, 256), np.float32)
    E = (rng.normal(0, 0.01, (C, d, 256, K))).astype(np.float32)

    # Adam state
    m_bias, v_bias = np.zeros_like(bias), np.zeros_like(bias)
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_E, v_E = np.zeros_like(E), np.zeros_like(E)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = len(yb)

            # Forward
            # Linear part: (B, C)
            lin = bias + np.sum(w[:, np.arange(d), xb.T], axis=1).T   # (B, C)
            # Interaction part
            # emb shape: (B, C, d, K) but we can compute per class
            inter = np.zeros((B, C), np.float32)
            for c in range(C):
                emb = E[c, np.arange(d), xb.T]          # (d, B, K)
                emb = emb.transpose(1, 0, 2)            # (B, d, K)
                sum_emb = emb.sum(axis=1)               # (B, K)
                sum_sq = (emb * emb).sum(axis=1)        # (B, K)
                inter[:, c] = 0.5 * ((sum_emb * sum_emb - sum_sq).sum(axis=1))

            logits = lin + inter                        # (B, C)
            # Softmax
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # Gradient of cross-entropy
            grad_logits = probs
            grad_logits[np.arange(B), yb] -= 1.0
            grad_logits /= B

            # Backward: split into linear and interaction grads
            # Linear gradients
            grad_bias = grad_logits.sum(axis=0)                     # (C,)
            grad_w = np.zeros_like(w)
            for c in range(C):
                for j in range(d):
                    vals = xb[:, j]
                    np.add.at(grad_w[c, j], vals, grad_logits[:, c])

            # Interaction gradients
            grad_E = np.zeros_like(E)
            for c in range(C):
                emb = E[c, np.arange(d), xb.T].transpose(1, 0, 2)   # (B, d, K)
                sum_emb = emb.sum(axis=1)[:, None, :]               # (B, 1, K)
                # d(inter)/dE = (sum_emb - emb) * grad_logits[:, c, None, None]
                g = grad_logits[:, c, None, None]                   # (B, 1, 1)
                grad_emb = (sum_emb - emb) * g                      # (B, d, K)
                for j in range(d):
                    vals = xb[:, j]
                    np.add.at(grad_E[c, j], vals, grad_emb[:, j, :])

            # L2 regularization on w and E (not on bias)
            grad_w += L2 * w
            grad_E += L2 * E

            # Adam update
            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8

            def adam_step(param, grad, m, v):
                m *= beta1; m += (1 - beta1) * grad
                v *= beta2; v += (1 - beta2) * grad * grad
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + eps)

            adam_step(bias, grad_bias, m_bias, v_bias)
            adam_step(w, grad_w, m_w, v_w)
            adam_step(E, grad_E, m_E, v_E)

    # Write weights
    magic = 0x464D3132  # "FM12"
    expected = 16 + 4 * (C + C * d * 256 + C * d * 256 * K)
    out = struct.pack("<4i", magic, d, K, C)
    out += bias.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += E.astype("<f4").tobytes()
    assert len(out) == expected
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-fm inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: 1 byte class index (argmax).
 * Weights format (little-endian):
 *   int32 magic=0x464D3132, int32 d, int32 K, int32 C
 *   float32 bias[C]
 *   float32 w[C][d][256]
 *   float32 E[C][d][256][K]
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
    if (nw < 16 || hd[0] != 0x464D3132) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d < 1 || K < 1) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 16 + 4L * (C + C * d * 256 + C * d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *w = bias + C;
    const float *E = w + (long)C * d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *logits = malloc(C * sizeof(float));
    float *sum_emb = malloc(K * sizeof(float));
    float *sum_sq = malloc(K * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) {
            logits[c] = bias[c];
            memset(sum_emb, 0, K * sizeof(float));
            memset(sum_sq, 0, K * sizeof(float));
            for (int j = 0; j < d; j++) {
                int v = xi[j];
                logits[c] += w[((long)c * d + j) * 256 + v];
                const float *emb = E + (((long)c * d + j) * 256 + v) * K;
                for (int f = 0; f < K; f++) {
                    float e = emb[f];
                    sum_emb[f] += e;
                    sum_sq[f] += e * e;
                }
            }
            float inter = 0.0f;
            for (int f = 0; f < K; f++) {
                inter += 0.5f * (sum_emb[f] * sum_emb[f] - sum_sq[f]);
            }
            logits[c] += inter;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(logits); free(sum_emb); free(sum_sq);
    return 0;
}
```