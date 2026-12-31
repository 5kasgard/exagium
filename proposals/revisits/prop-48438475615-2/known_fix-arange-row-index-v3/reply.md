```hypothesis
Family: label-fm (Factorization Machine with 8-dimensional embeddings).
Why: Adult has mixed categorical/ordinal features; FM captures pairwise interactions efficiently via low-rank embeddings, improving over linear while staying fast.
Failure sign: If dev accuracy <= 0.8524 (label-linear) or inference cost exceeds label-linear significantly.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters
SEED = 1
K = 8
LR = 0.01
L2 = 1e-4
BATCH = 256
MAX_EPOCHS = 30

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = b"".join(records(sys.argv[2]))
    y_bytes = b"".join(records(sys.argv[3]))
    d = card["input"]["bytes"]
    assert d == 14
    X = np.frombuffer(X_bytes, dtype=np.uint8).reshape(-1, d)
    y = np.frombuffer(y_bytes, dtype=np.uint8).astype(np.int64)

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    bias = np.float32(0.0)
    W_lin = rng.normal(0, 0.01, size=(d, 256)).astype(np.float32)
    V = rng.normal(0, 0.01, size=(d, 256, K)).astype(np.float32)

    # Adam state
    m_bias, v_bias = np.float32(0.0), np.float32(0.0)
    m_W = np.zeros_like(W_lin)
    v_W = np.zeros_like(W_lin)
    m_V = np.zeros_like(V)
    v_V = np.zeros_like(V)

    t = 0
    n = X.shape[0]

    def sigmoid(x):
        return 1.0 / (1.0 + np.exp(-x))

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            X_batch = X[idx]
            y_batch = y[idx]
            batch_size = X_batch.shape[0]

            # Forward pass
            lin = bias + np.sum(W_lin[np.arange(d), X_batch.T], axis=0)
            emb = V[np.arange(d), X_batch.T]  # (d, batch, K)
            sum_v = np.sum(emb, axis=0)
            sum_v2 = np.sum(emb ** 2, axis=0)
            inter = 0.5 * np.sum(sum_v ** 2 - sum_v2, axis=1)
            logits = lin + inter
            preds = sigmoid(logits)

            # Gradient
            dlogits = (preds - y_batch) / batch_size

            dbias = np.sum(dlogits)

            dW = np.zeros_like(W_lin)
            for i in range(d):
                idx_i = X_batch[:, i]
                np.add.at(dW[i], idx_i, dlogits)

            dV = np.zeros_like(V)
            for i in range(d):
                idx_i = X_batch[:, i]
                grad_emb = dlogits[:, None] * (sum_v - emb[i])
                np.add.at(dV[i], idx_i, grad_emb)

            # L2 regularization
            dW += 2 * L2 * W_lin
            dV += 2 * L2 * V

            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8

            # Update bias
            m_bias = beta1 * m_bias + (1 - beta1) * dbias
            v_bias = beta2 * v_bias + (1 - beta2) * dbias * dbias
            m_hat = m_bias / (1 - beta1 ** t)
            v_hat = v_bias / (1 - beta2 ** t)
            bias -= LR * m_hat / (np.sqrt(v_hat) + eps)

            # Update W_lin
            m_W = beta1 * m_W + (1 - beta1) * dW
            v_W = beta2 * v_W + (1 - beta2) * dW * dW
            m_hat = m_W / (1 - beta1 ** t)
            v_hat = v_W / (1 - beta2 ** t)
            W_lin -= LR * m_hat / (np.sqrt(v_hat) + eps)

            # Update V
            m_V = beta1 * m_V + (1 - beta1) * dV
            v_V = beta2 * v_V + (1 - beta2) * dV * dV
            m_hat = m_V / (1 - beta1 ** t)
            v_hat = v_V / (1 - beta2 ** t)
            V -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights
    magic = 0x464D4C31  # "FML1"
    C = 2
    header = struct.pack("<4I", magic, d, K, C)
    out = header
    out += struct.pack("<f", bias)
    out += W_lin.astype("<f4").tobytes()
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 14 || K != 8 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 16 + 4 + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *bias = (float *)(hd + 4);
    float *lin = bias + 1;
    float *emb = lin + d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float linear = *bias;
        for (int j = 0; j < d; j++) linear += lin[j * 256 + xi[j]];

        float sum_v[8] = {0};
        float sum_v2[8] = {0};
        for (int j = 0; j < d; j++) {
            float *v = emb + (j * 256 + xi[j]) * K;
            for (int l = 0; l < K; l++) {
                sum_v[l] += v[l];
                sum_v2[l] += v[l] * v[l];
            }
        }
        float inter = 0.0f;
        for (int l = 0; l < K; l++) inter += 0.5f * (sum_v[l] * sum_v[l] - sum_v2[l]);

        float logit = linear + inter;
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```