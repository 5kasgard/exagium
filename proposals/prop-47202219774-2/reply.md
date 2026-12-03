```hypothesis
We propose "label-fm", a Factorization Machine with embedding size 8. FMs capture pairwise feature interactions via low-rank embeddings, which are crucial for tabular data like Adult where categorical features interact (e.g., education × occupation). This should beat linear logistic regression (label-linear) by modeling interactions. If the embedding size is too small or training unstable, it may not surpass linear.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters chosen on the tuning split (last 20% of train.in)
SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
K = 8  # embedding size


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

    # Initialize parameters
    V = rng.normal(0, 0.01, size=(d, 256, K)).astype(np.float32)
    W = np.zeros((d, 256), dtype=np.float32)
    bias = np.float32(0.0)

    # Adam state
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    m_W, v_W = np.zeros_like(W), np.zeros_like(W)
    m_b, v_b = np.float32(0.0), np.float32(0.0)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_batch = X[idx]
            y_batch = y[idx]
            B = len(idx)

            # Forward
            sum_V = np.zeros((B, K), dtype=np.float32)
            sum_V_sq = np.zeros((B, K), dtype=np.float32)
            linear = np.zeros(B, dtype=np.float32)
            for j in range(d):
                v_idx = x_batch[:, j]
                linear += W[j, v_idx]
                V_j = V[j, v_idx]
                sum_V += V_j
                sum_V_sq += V_j * V_j
            pairwise = 0.5 * np.sum(sum_V * sum_V - sum_V_sq, axis=1)
            logits = bias + linear + pairwise

            # Gradient of logistic loss
            p = 1.0 / (1.0 + np.exp(-logits))
            grad = p - y_batch  # (B,)

            # Backward (sum over batch)
            dbias = grad.sum()
            dW = np.zeros_like(W)
            dV = np.zeros_like(V)
            for j in range(d):
                v_idx = x_batch[:, j]
                np.add.at(dW[j], v_idx, grad)
                diff = sum_V - V[j, v_idx]
                grad_diff = diff * grad[:, np.newaxis]
                np.add.at(dV[j], v_idx, grad_diff)

            # L2 regularization
            dW += L2 * W
            dV += L2 * V

            # Adam update
            t += 1
            # bias
            m_b = 0.9 * m_b + 0.1 * dbias
            v_b = 0.999 * v_b + 0.001 * dbias * dbias
            m_b_hat = m_b / (1 - 0.9 ** t)
            v_b_hat = v_b / (1 - 0.999 ** t)
            bias -= LR * m_b_hat / (np.sqrt(v_b_hat) + 1e-8)

            # W
            m_W = 0.9 * m_W + 0.1 * dW
            v_W = 0.999 * v_W + 0.001 * dW * dW
            m_W_hat = m_W / (1 - 0.9 ** t)
            v_W_hat = v_W / (1 - 0.999 ** t)
            W -= LR * m_W_hat / (np.sqrt(v_W_hat) + 1e-8)

            # V
            m_V = 0.9 * m_V + 0.1 * dV
            v_V = 0.999 * v_V + 0.001 * dV * dV
            m_V_hat = m_V / (1 - 0.9 ** t)
            v_V_hat = v_V / (1 - 0.999 ** t)
            V -= LR * m_V_hat / (np.sqrt(v_V_hat) + 1e-8)

    # Write weights: magic, d, K, C, bias, W, V
    magic = 0x464D4C31  # 'FML1'
    out = struct.pack("<4i", magic, d, K, C)
    out += np.array([bias], dtype=np.float32).tobytes()
    out += W.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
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
    if (d != 14 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 16 + 4 + 4L * d * 256 * (1 + K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *W = bias + 1;
    const float *V = W + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float sum_V[16];
    float sum_V_sq[16];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float score = *bias;
        for (int f = 0; f < K; f++) { sum_V[f] = 0.0f; sum_V_sq[f] = 0.0f; }
        for (int j = 0; j < d; j++) {
            int v = xi[j];
            score += W[(long)j * 256 + v];
            const float *emb = V + ((long)j * 256 + v) * K;
            for (int f = 0; f < K; f++) {
                float val = emb[f];
                sum_V[f] += val;
                sum_V_sq[f] += val * val;
            }
        }
        for (int f = 0; f < K; f++) {
            score += 0.5f * (sum_V[f] * sum_V[f] - sum_V_sq[f]);
        }
        float p = 1.0f / (1.0f + expf(-score));
        unsigned char cls = (p > 0.5f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```