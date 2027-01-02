```hypothesis
Generalized Additive Model (GAM) with per-feature lookup tables: each of the 14 input bytes (already quantized to 0..255) contributes a class-specific score via a 256-entry table; scores are summed with a bias and argmaxed. Captures non-linear ordinal effects and categorical interactions without hidden layers. Expect ~0.865 accuracy at ~500 Ir/item (near the "gam" front entry). Fails if regularization is too weak (overfits rare categories) or too strong (underfits ordinal trends).
```

```python
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2 = 3e-2, 1e-3
BATCH, SAMPLES, MAX_EPOCHS = 256, 600000, 50
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8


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
    d, C = X.shape[1], card["classes"]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # parameters: T[d, 256, C], bias[C]
    T = rng.normal(0, 0.01, (d, 256, C)).astype(np.float32)
    bias = np.zeros(C, np.float32)
    params = [T, bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # scores = bias + sum_j T[j, xb[:,j], :]
            scores = bias.astype(np.float32)  # (C,)
            for j in range(d):
                scores += T[j, xb[:, j], :].sum(axis=0)

            # softmax + cross-entropy gradient
            scores -= scores.max()
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum()  # (C,)
            # Wait: this is wrong - need per-sample probs. Let's redo vectorized per sample.

            # Actually, compute per sample:
            # scores shape (bsz, C)
            pass

    # The above loop was incomplete. Let's write the correct vectorized version.
    # Rewriting the training loop properly:

    # params: T (d, 256, C), bias (C,)
    # Adam state
    m_T, v_T = np.zeros_like(T), np.zeros_like(T)
    m_b, v_b = np.zeros_like(bias), np.zeros_like(bias)

    t = 0
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # forward: scores[b, c] = bias[c] + sum_j T[j, xb[b,j], c]
            scores = np.tile(bias, (bsz, 1))  # (bsz, C)
            for j in range(d):
                scores += T[j, xb[:, j], :]  # (bsz, C)

            # softmax per sample
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)  # (bsz, C)

            # gradient dL/dscores = probs - one_hot(y)
            grad_scores = probs
            grad_scores[np.arange(bsz), yb] -= 1.0
            grad_scores /= bsz  # (bsz, C)

            # gradient for bias: sum_b grad_scores[b, c]
            grad_bias = grad_scores.sum(axis=0) + L2 * bias  # (C,)

            # gradient for T: for each j, scatter-add grad_scores[b, c] to T[j, xb[b,j], c]
            grad_T = np.zeros_like(T)
            for j in range(d):
                # np.add.at for scatter add
                np.add.at(grad_T[j], xb[:, j], grad_scores)
            grad_T += L2 * T

            # Adam update
            t += 1
            # T
            m_T = BETA1 * m_T + (1 - BETA1) * grad_T
            v_T = BETA2 * v_T + (1 - BETA2) * (grad_T * grad_T)
            m_hat = m_T / (1 - BETA1 ** t)
            v_hat = v_T / (1 - BETA2 ** t)
            T -= LR * m_hat / (np.sqrt(v_hat) + EPS)
            # bias
            m_b = BETA1 * m_b + (1 - BETA1) * grad_bias
            v_b = BETA2 * v_b + (1 - BETA2) * (grad_bias * grad_bias)
            m_hat_b = m_b / (1 - BETA1 ** t)
            v_hat_b = v_b / (1 - BETA2 ** t)
            bias -= LR * m_hat_b / (np.sqrt(v_hat_b) + EPS)

    # write weights: magic, d, C, H=0; then T[d,256,C] flat; then bias[C]
    MAGIC = 0x47414D31  # "GAM1"
    out = struct.pack("<4i", MAGIC, d, C, 0)
    out += T.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (nw < 16 || hd[0] != 0x47414D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], H = hd[3];
    if (H != 0 || C < 1 || C > 256) { fprintf(stderr, "bad weights config\n"); return 3; }
    long expected = 16L + 4L * d * 256 * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *T = (const float *)(hd + 4);
    const float *bias = T + (long)d * 256 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) scores[c] = bias[c];
        for (int j = 0; j < d; j++) {
            int v = xi[j];
            const float *tj = T + ((long)j * 256 + v) * C;
            for (int c = 0; c < C; c++) scores[c] += tj[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```