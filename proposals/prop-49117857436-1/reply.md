```hypothesis
A shallow MLP with learned byte embeddings (position-agnostic) and two ReLU hidden layers. Embeddings capture byte similarity (e.g., letters cluster), while hidden layers model interactions across the 16-byte context. This should surpass Kneser-Ney by learning distributed representations and non-linear context mixing, yet remain fast: ~15k multiply-adds/item. Failure would be dev accuracy ≤ 0.5157 or Ir/item > 50k.
```

```python
import json, math, struct, sys

import numpy as np

# hyper-parameters (chosen on tuning split)
E = 32          # embedding size
H1 = 128        # first hidden layer
H2 = 64         # second hidden layer
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 20

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_cross_entropy_grad(logits, targets):
    # logits: (B, C), targets: (B,)
    B = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits, dtype=np.float32)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(B), targets] -= 1.0
    return probs / B  # gradient w.r.t. logits

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # parameters
    emb = (rng.normal(0, 0.01, (256, E))).astype(np.float32)
    W1 = (rng.normal(0, math.sqrt(2.0 / (d * E)), (d * E, H1))).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / H1), (H1, H2))).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    W3 = (rng.normal(0, math.sqrt(2.0 / H2), (H2, C))).astype(np.float32)
    b3 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2, W3, b3]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]                 # (B, d)
            yb = y[idx]                 # (B,)

            # forward
            B = xb.shape[0]
            # embedding lookup: (B, d, E)
            emb_x = emb[xb]             # numpy advanced indexing
            flat = emb_x.reshape(B, d * E)
            h1 = np.maximum(flat @ W1 + b1, 0, dtype=np.float32)
            h2 = np.maximum(h1 @ W2 + b2, 0, dtype=np.float32)
            logits = h2 @ W3 + b3

            # loss gradient
            g_logits = softmax_cross_entropy_grad(logits, yb)   # (B, C)

            # backward
            g_W3 = h2.T @ g_logits
            g_b3 = g_logits.sum(axis=0)
            g_h2 = g_logits @ W3.T
            g_h2[h2 <= 0] = 0

            g_W2 = h1.T @ g_h2
            g_b2 = g_h2.sum(axis=0)
            g_h1 = g_h2 @ W2.T
            g_h1[h1 <= 0] = 0

            g_W1 = flat.T @ g_h1
            g_b1 = g_h1.sum(axis=0)
            g_flat = g_h1 @ W1.T

            # embedding gradient
            g_emb = np.zeros_like(emb)
            g_emb_x = g_flat.reshape(B, d, E)
            np.add.at(g_emb, xb, g_emb_x)

            grads = [g_emb, g_W1, g_b1, g_W2, g_b2, g_W3, g_b3]
            # L2 regularization (skip embeddings)
            for i in [1, 3, 5]:
                grads[i] += L2 * params[i]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # pack weights
    # header: magic, d, E, H1, H2, C
    header = struct.pack("<6i", 0x454D424D, d, E, H1, H2, C)
    body = b"".join(p.astype("<f4").tobytes() for p in params)
    open(sys.argv[4], "wb").write(header + body)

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

/* matrix-vector multiply: y = x @ W + b, x:(1,m), W:(m,n), b:(n) -> y:(1,n) */
static void gemv(const float *x, const float *W, const float *b, float *y, int m, int n) {
    for (int j = 0; j < n; j++) {
        float sum = b[j];
        for (int i = 0; i < m; i++) sum += x[i] * W[(size_t)i * n + j];
        y[j] = sum;
    }
}

static void relu_inplace(float *x, int n) {
    for (int i = 0; i < n; i++) if (x[i] < 0) x[i] = 0;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 24) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x454D424D) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], E = hd[2], H1 = hd[3], H2 = hd[4], C = hd[5];
    if (d != 16 || C != 65 || E <= 0 || H1 <= 0 || H2 <= 0) { fprintf(stderr, "bad dims\n"); return 3; }

    size_t expected = 24 +
        (size_t)256 * E * 4 +
        (size_t)d * E * H1 * 4 + (size_t)H1 * 4 +
        (size_t)H1 * H2 * 4 + (size_t)H2 * 4 +
        (size_t)H2 * C * 4 + (size_t)C * 4;
    if ((size_t)nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(wb + 24);
    const float *emb = p; p += 256 * E;
    const float *W1 = p; p += (size_t)d * E * H1;
    const float *b1 = p; p += H1;
    const float *W2 = p; p += (size_t)H1 * H2;
    const float *b2 = p; p += H2;
    const float *W3 = p; p += (size_t)H2 * C;
    const float *b3 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *emb_concat = malloc((size_t)d * E * sizeof(float));
    float *h1 = malloc((size_t)H1 * sizeof(float));
    float *h2 = malloc((size_t)H2 * sizeof(float));
    float *logits = malloc((size_t)C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* embedding concat */
        float *dst = emb_concat;
        for (int j = 0; j < d; j++) {
            const float *src = emb + (size_t)xi[j] * E;
            memcpy(dst, src, E * sizeof(float));
            dst += E;
        }

        /* h1 = relu(emb_concat @ W1 + b1) */
        gemv(emb_concat, W1, b1, h1, d * E, H1);
        relu_inplace(h1, H1);

        /* h2 = relu(h1 @ W2 + b2) */
        gemv(h1, W2, b2, h2, H1, H2);
        relu_inplace(h2, H2);

        /* logits = h2 @ W3 + b3 */
        gemv(h2, W3, b3, logits, H2, C);

        /* argmax */
        unsigned char best = 0;
        float best_val = logits[0];
        for (int c = 1; c < C; c++) if (logits[c] > best_val) { best_val = logits[c]; best = (unsigned char)c; }
        put_rec(stdout, &best, 1);
    }

    free(emb_concat); free(h1); free(h2); free(logits);
    free(wb); if (x) free(x);
    return 0;
}
```