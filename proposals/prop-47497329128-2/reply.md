```hypothesis
Family: label-fm (factorization machine with per-field embeddings).
Adult tabular data has strong feature interactions (e.g., education×occupation). FMs capture pairwise interactions via low-rank embeddings (K=8), adding only O(d*K) parameters per class. The sum-of-embeddings trick makes inference O(d*K) ~112 ops, competitive with label-mlp16. Expected dev accuracy >0.855 (beating label-linear 0.8524) at similar instruction cost. Failure if dev accuracy ≤0.8524 or instructions/item >2500.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
K = 8  # embedding dimension

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X_bytes = b"".join(records(sys.argv[2]))
    X = np.frombuffer(X_bytes, dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    w0 = np.zeros(C, dtype=np.float32)
    linear = np.zeros((C, d, 256), dtype=np.float32)
    emb = np.zeros((C, d, 256, K), dtype=np.float32)

    scale = math.sqrt(6.0 / (d * K))
    emb[:] = rng.uniform(-scale, scale, size=emb.shape).astype(np.float32)
    linear[:] = rng.uniform(-0.01, 0.01, size=linear.shape).astype(np.float32)

    params = [w0, linear, emb]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            B = xb.shape[0]

            logits = np.zeros((B, C), dtype=np.float32)
            sum_emb = np.zeros((B, C, K), dtype=np.float32)
            sum_sq_emb = np.zeros((B, C, K), dtype=np.float32)

            for c in range(C):
                ls = w0[c]
                for j in range(d):
                    ls += linear[c, j, xb[:, j]]
                se = np.zeros((B, K), dtype=np.float32)
                sse = np.zeros((B, K), dtype=np.float32)
                for j in range(d):
                    e = emb[c, j, xb[:, j]]
                    se += e
                    sse += e * e
                sum_emb[:, c] = se
                sum_sq_emb[:, c] = sse
                pairwise = 0.5 * np.sum(se * se - sse, axis=1)
                logits[:, c] = ls + pairwise

            max_logit = np.max(logits, axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logit)
            probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
            dlogits = probs
            dlogits[np.arange(B), yb] -= 1.0
            dlogits = dlogits.astype(np.float32)

            grad_w0 = np.zeros(C, dtype=np.float32)
            grad_linear = np.zeros_like(linear)
            grad_emb = np.zeros_like(emb)

            for c in range(C):
                dc = dlogits[:, c]
                grad_w0[c] = np.sum(dc)
                for j in range(d):
                    np.add.at(grad_linear[c, j], xb[:, j], dc)
                for j in range(d):
                    e = emb[c, j, xb[:, j]]
                    g = dc[:, None] * (sum_emb[:, c] - e)
                    np.add.at(grad_emb[c, j], xb[:, j], g)

            grad_w0 += L2 * w0
            grad_linear += L2 * linear
            grad_emb += L2 * emb

            grads = [grad_w0, grad_linear, grad_emb]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    magic = 0x464D4C31
    header = struct.pack("<4i", magic, d, K, C)
    out = bytearray(header)
    out += w0.astype("<f4").tobytes()
    out += linear.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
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
    if (C != 2 || d != 14 || K != 8) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected_floats = C + (long)C * d * 256 + (long)C * d * 256 * K;
    if (nw != 16 + 4 * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *w0 = (const float *)(hd + 4);
    const float *linear = w0 + C;
    const float *emb = linear + (long)C * d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float scores[2] = {0.0f, 0.0f};
        for (int c = 0; c < C; c++) {
            scores[c] = w0[c];
            for (int j = 0; j < d; j++) {
                scores[c] += linear[((long)c * d + j) * 256 + xi[j]];
            }
            float sum_emb[8] = {0};
            float sum_sq_emb[8] = {0};
            for (int j = 0; j < d; j++) {
                const float *e = emb + (((long)c * d + j) * 256 + xi[j]) * K;
                for (int f = 0; f < K; f++) {
                    float val = e[f];
                    sum_emb[f] += val;
                    sum_sq_emb[f] += val * val;
                }
            }
            float pairwise = 0.0f;
            for (int f = 0; f < K; f++) {
                pairwise += sum_emb[f] * sum_emb[f] - sum_sq_emb[f];
            }
            scores[c] += 0.5f * pairwise;
        }

        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```