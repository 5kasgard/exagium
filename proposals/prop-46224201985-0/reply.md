```hypothesis
Family: label-fm (Factorization Machine). Learns per-feature-value embeddings (dim=4) and linear weights for two classes, capturing pairwise interactions via efficient dot-product trick. Should beat linear on tabular data with categorical features at similar inference cost (O(d*K) vs linear's O(d)). Failure if dev accuracy <= 0.8524 or Ir/item > 1000.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
K = 4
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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    bias = np.zeros(C, np.float32)
    linear = rng.uniform(-0.01, 0.01, (C, d, 256)).astype(np.float32)
    embed = rng.uniform(-0.01, 0.01, (C, d, 256, K)).astype(np.float32)

    # Adam state
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    m_bias, v_bias = np.zeros_like(bias), np.zeros_like(bias)
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_emb, v_emb = np.zeros_like(embed), np.zeros_like(embed)

    for epoch in range(MAX_EPOCHS):
        perm = rng.permutation(n)
        for start in range(0, n, BATCH):
            idx = perm[start:start+BATCH]
            Xb, yb = X[idx], y[idx]
            Nb = Xb.shape[0]

            # Forward
            scores = np.zeros((Nb, C), np.float32)
            linear_sums = np.zeros((Nb, C), np.float32)
            emb_sums = np.zeros((Nb, C, K), np.float32)
            emb_sq_sums = np.zeros((Nb, C), np.float32)
            for c in range(C):
                ls = np.zeros(Nb, np.float32)
                es = np.zeros((Nb, K), np.float32)
                ess = np.zeros(Nb, np.float32)
                for j in range(d):
                    v = Xb[:, j]
                    ls += linear[c, j, v]
                    e = embed[c, j, v]
                    es += e
                    ess += np.sum(e * e, axis=1)
                linear_sums[:, c] = ls
                emb_sums[:, c] = es
                emb_sq_sums[:, c] = ess
                scores[:, c] = bias[c] + ls + 0.5 * (np.sum(es * es, axis=1) - ess)

            # Softmax + cross-entropy gradient
            max_s = np.max(scores, axis=1, keepdims=True)
            exp_s = np.exp(scores - max_s)
            probs = exp_s / np.sum(exp_s, axis=1, keepdims=True)
            grad_scores = probs.copy()
            grad_scores[np.arange(Nb), yb] -= 1.0
            grad_scores /= Nb

            # Gradients
            dbias = np.sum(grad_scores, axis=0).astype(np.float32)
            dlinear = np.zeros_like(linear)
            dembed = np.zeros_like(embed)

            for c in range(C):
                g = grad_scores[:, c]
                for j in range(d):
                    np.add.at(dlinear[c, j], Xb[:, j], g)
                s = emb_sums[:, c]
                for j in range(d):
                    v = Xb[:, j]
                    e_vals = embed[c, j, v]
                    grad_emb = (s - e_vals) * g[:, np.newaxis]
                    np.add.at(dembed[c, j], v, grad_emb)

            # Adam updates with L2
            t += 1
            # bias
            m_bias = beta1 * m_bias + (1 - beta1) * dbias
            v_bias = beta2 * v_bias + (1 - beta2) * dbias * dbias
            bias -= LR * (m_bias / (1 - beta1 ** t)) / (np.sqrt(v_bias / (1 - beta2 ** t)) + eps)
            # linear
            dlinear += L2 * linear
            m_lin = beta1 * m_lin + (1 - beta1) * dlinear
            v_lin = beta2 * v_lin + (1 - beta2) * dlinear * dlinear
            linear -= LR * (m_lin / (1 - beta1 ** t)) / (np.sqrt(v_lin / (1 - beta2 ** t)) + eps)
            # embed
            dembed += L2 * embed
            m_emb = beta1 * m_emb + (1 - beta1) * dembed
            v_emb = beta2 * v_emb + (1 - beta2) * dembed * dembed
            embed -= LR * (m_emb / (1 - beta1 ** t)) / (np.sqrt(v_emb / (1 - beta2 ** t)) + eps)

    # Save weights: magic, d, K, C, bias[C], linear[C][d][256], embed[C][d][256][K]
    magic = 0x464D3231  # "FM21"
    out = struct.pack("<4i", magic, d, K, C)
    out += bias.astype("<f4").tobytes()
    out += linear.astype("<f4").tobytes()
    out += embed.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x464D3231) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || K < 1 || K > 32 || d < 1 || d > 256) {
        fprintf(stderr, "bad header dims\n"); return 3;
    }
    long expected = 16L + 4L * C * (1L + (long)d * 256 * (1L + K));
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *linear = bias + C;
    const float *embed = linear + (long)C * d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_emb = (float *)malloc(sizeof(float) * K);
    float *scores = (float *)malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) {
            float linear_sum = bias[c];
            for (int m = 0; m < K; m++) sum_emb[m] = 0.0f;
            float sum_sq = 0.0f;

            for (int j = 0; j < d; j++) {
                uint8_t v = xi[j];
                linear_sum += linear[((long)c * d + j) * 256 + v];
                const float *e = embed + ((long)c * d * 256 + j * 256 + v) * K;
                for (int m = 0; m < K; m++) {
                    float val = e[m];
                    sum_emb[m] += val;
                    sum_sq += val * val;
                }
            }
            float dot = 0.0f;
            for (int m = 0; m < K; m++) dot += sum_emb[m] * sum_emb[m];
            float pairwise = 0.5f * (dot - sum_sq);
            scores[c] = linear_sum + pairwise;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```