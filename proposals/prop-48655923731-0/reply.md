```hypothesis
Family: label-poly2 (degree-2 polynomial logistic regression). All 64 inputs are ordinal (0..16), so pairwise products capture local stroke interactions (corners, curves) that a linear model misses. With 2080 features (64 linear + 2016 pairwise) and strong L2 regularization, this convex model should exceed label-linear's 0.9613 accuracy while staying well below label-mlp16's 8685 Ir/item. Failure: dev accuracy ≤ 0.9613 or Ir/item ≥ 8685.
```
```python
"""label-poly2: Degree-2 polynomial logistic regression for ordinal byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Features: 64 standardized ordinal + 2016 pairwise products. Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights: magic 0x324C4F50 ('POL2'), d, n_pairs, C; float32 mu[d], sigma[d], W[(d+n_pairs)*C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x324C4F50  # 'POL2' little-endian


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
    d = card["input"]["bytes"]  # 64
    C = card["classes"]  # 10
    n = X.shape[0]

    # Standardize ordinal features (all are ordinal per card)
    Xf = X.astype(np.float64)
    mu = Xf.mean(axis=0)
    sigma = Xf.std(axis=0)
    sigma[sigma == 0] = 1.0
    Z = ((Xf - mu) / sigma).astype(np.float32)  # (n, d)

    # Pairwise products
    pairs = []
    for j in range(d):
        for k in range(j + 1, d):
            pairs.append(Z[:, j] * Z[:, k])
    Z_pairs = np.column_stack(pairs) if pairs else np.empty((n, 0), dtype=np.float32)

    # Combined features
    Z_all = np.hstack([Z, Z_pairs])  # (n, d + n_pairs)
    n_features = Z_all.shape[1]  # 64 + 2016 = 2080
    n_pairs = n_features - d

    # Initialize weights
    rng = np.random.default_rng(SEED)
    W = np.zeros((n_features, C), dtype=np.float32)
    b = np.zeros(C, dtype=np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, y_idx):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_idx)), y_idx] -= 1.0
        return probs / len(y_idx)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z_batch = Z_all[idx]
            y_batch = y[idx]

            logits = z_batch @ W + b
            grad_logits = softmax_grad(logits, y_batch).astype(np.float32)

            grad_W = z_batch.T @ grad_logits + L2 * W
            grad_b = grad_logits.sum(axis=0)

            t += 1
            grads = [grad_W, grad_b]
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9
                m += 0.1 * gr
                v *= 0.999
                v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights
    header = struct.pack("<4i", MAGIC, d, n_pairs, C)
    mu_bytes = mu.astype(np.float32).tobytes()
    sigma_bytes = sigma.astype(np.float32).tobytes()
    W_bytes = W.astype(np.float32).tobytes()
    b_bytes = b.astype(np.float32).tobytes()

    with open(sys.argv[4], "wb") as f:
        f.write(header)
        f.write(mu_bytes)
        f.write(sigma_bytes)
        f.write(W_bytes)
        f.write(b_bytes)


if __name__ == "__main__":
    main()
```
```c
/* label-poly2: Degree-2 polynomial logistic regression for ordinal byte features.
 * ./infer weights.bin in.rec N
 * Each input record is d bytes (0-255). Output is one byte: argmax class.
 * Weights format: magic 0x324C4F50, int32 d, n_pairs, C; float32 mu[d], sigma[d], W[(d+n_pairs)*C], b[C]. */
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x324C4F50) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], n_pairs = hd[2], C = hd[3];
    if (d != 64 || C < 1 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int n_features = d + n_pairs;
    long expected = 16L + 4L * d * 2 + 4L * n_features * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    float *mu = (float *)(hd + 4);
    float *sigma = mu + d;
    float *W = sigma + d;
    float *b = W + (long)n_features * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) {
            z[j] = (xi[j] - mu[j]) / sigma[j];
        }

        for (int c = 0; c < C; c++) scores[c] = b[c];

        for (int j = 0; j < d; j++) {
            float zj = z[j];
            const float *wj = W + (long)j * C;
            for (int c = 0; c < C; c++) scores[c] += zj * wj[c];
        }

        int idx = d;
        for (int j = 0; j < d; j++) {
            float zj = z[j];
            for (int k = j + 1; k < d; k++) {
                float val = zj * z[k];
                const float *w = W + (long)idx * C;
                for (int c = 0; c < C; c++) scores[c] += val * w[c];
                idx++;
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(z);
    free(scores);
    if (x) free(x);
    free(wb);
    return 0;
}
```