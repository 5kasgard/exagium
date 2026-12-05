```hypothesis
Family: label-factngram (factorized n-gram). It factorizes the 16-gram probability tensor into a sum of K rank-1 components: each component is a product of per-position embeddings, scored by output weights. This captures high-order character interactions (like Kneser-Ney) but generalizes across similar contexts via shared embeddings (morphological patterns), which fixed n-grams cannot. Inference is fast: 16*K additions, K exps, and 65*K multiply-adds per item. Failure: dev accuracy ≤ 0.5157 (label-kn) or non-deterministic training.
```

```python
import json, math, struct, sys

import numpy as np

K = 64
SEED, LR, L2, BATCH, EPOCHS = 1, 0.01, 1e-4, 256, 20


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
    e = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)
    W = rng.normal(0, 0.01, (C, K)).astype(np.float32)

    m_e, v_e = np.zeros_like(e), np.zeros_like(e)
    m_W, v_W = np.zeros_like(W), np.zeros_like(W)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            B = len(yb)

            s_vals = np.zeros((B, K), np.float32)
            for pos in range(d):
                s_vals += e[pos, xb[:, pos], :]

            max_s = s_vals.max(axis=1, keepdims=True)
            exp_s = np.exp(s_vals - max_s)

            scores = exp_s @ W.T
            max_scores = scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores - max_scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)

            grad_scores = probs
            grad_scores[np.arange(B), yb] -= 1.0
            grad_scores /= B

            grad_W = grad_scores.T @ exp_s + L2 * W
            grad_exp_s = grad_scores @ W
            grad_s = grad_exp_s * exp_s

            grad_e = np.zeros_like(e)
            for pos in range(d):
                np.add.at(grad_e[pos], xb[:, pos], grad_s)
            grad_e += L2 * e

            t += 1
            for param, grad, m, v in [(W, grad_W, m_W, v_W), (e, grad_e, m_e, v_e)]:
                m *= beta1; m += (1 - beta1) * grad
                v *= beta2; v += (1 - beta2) * grad * grad
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + eps)

    magic = 0x46414354
    out = struct.pack("<4i", magic, d, K, C)
    out += e.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x46414354) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 16 || C != 65 || K <= 0 || K > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + (long)d * 256 * K * 4 + (long)C * K * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *e = (const float *)(hd + 4);
    const float *W = e + (long)d * 256 * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *s = malloc(K * sizeof(float));
    float *exp_s = malloc(K * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int kk = 0; kk < K; kk++) s[kk] = 0.0f;
        for (int p = 0; p < d; p++) {
            unsigned char byte = xi[p];
            const float *e_pb = e + ((long)p * 256 + byte) * K;
            for (int kk = 0; kk < K; kk++) s[kk] += e_pb[kk];
        }

        float max_s = s[0];
        for (int kk = 1; kk < K; kk++) if (s[kk] > max_s) max_s = s[kk];
        for (int kk = 0; kk < K; kk++) exp_s[kk] = expf(s[kk] - max_s);

        for (int c = 0; c < C; c++) {
            float sum = 0.0f;
            const float *Wc = W + (long)c * K;
            for (int kk = 0; kk < K; kk++) sum += Wc[kk] * exp_s[kk];
            scores[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(s); free(exp_s); free(scores);
    return 0;
}
```