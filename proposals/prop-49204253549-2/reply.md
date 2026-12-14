```hypothesis
We propose a factorization machine (FM) with 4 latent factors (label-fm). FMs capture pairwise feature interactions via low-rank embeddings, which are crucial for tabular data with mixed categorical and ordinal features. The model uses per-value embeddings (scaled by z-score for ordinal features) and a linear term, trained with Adam. It should exceed label-linear's 0.8524 dev accuracy; if it does not, the interaction modeling is not beneficial for this task.
```

```python
import json, math, struct, sys

import numpy as np

K = 4                 # latent dimension
SEED = 1
LR = 1e-2
L2 = 1e-4
BATCH = 64
EPOCHS = 30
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
    d = X.shape[1]
    C = card["classes"]
    types = card["input"]["types"]
    rng = np.random.default_rng(SEED)

    # ordinal normalization
    norm = np.ones((d, 256), dtype=np.float32)
    for j, t in enumerate(types):
        if t == "ordinal":
            v = X[:, j].astype(np.float64)
            mu, sd = v.mean(), v.std() or 1.0
            norm[j] = ((np.arange(256, dtype=np.float64) - mu) / sd).astype(np.float32)

    # parameters per class: bias, linear[d*256], emb[d*256*K]
    param_shapes = [(1,), (d * 256,), (d * 256 * K,)]
    params = []
    for _ in range(C):
        cls_params = []
        for shape in param_shapes:
            p = rng.uniform(-0.01, 0.01, shape).astype(np.float32)
            cls_params.append(p)
        # scale ordinal embeddings by norm
        emb = cls_params[2].reshape(d, 256, K)
        for j, t in enumerate(types):
            if t == "ordinal":
                emb[j] *= norm[j, :, None]
        params.append(cls_params)

    # Adam state
    state = []
    for cls in range(C):
        cls_state = []
        for p in params[cls]:
            cls_state.append((np.zeros_like(p), np.zeros_like(p)))
        state.append(cls_state)

    n = X.shape[0]
    steps = 0
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            m = len(yb)

            # forward
            scores = np.zeros((m, C), dtype=np.float32)
            sum_emb = np.zeros((m, C, K), dtype=np.float32)
            sum_emb_sq = np.zeros((m, C, K), dtype=np.float32)
            for c in range(C):
                bias, lin, emb = params[c]
                scores[:, c] = bias
                emb = emb.reshape(d, 256, K)
                for j in range(d):
                    v = xb[:, j]
                    scores[:, c] += lin[j * 256 + v]
                    e = emb[j, v]  # (m, K)
                    sum_emb[:, c] += e
                    sum_emb_sq[:, c] += e * e
                interaction = 0.5 * np.sum(sum_emb[:, c] ** 2 - sum_emb_sq[:, c], axis=1)
                scores[:, c] += interaction

            # softmax + cross-entropy gradient
            max_s = scores.max(axis=1, keepdims=True)
            exp_s = np.exp(scores - max_s)
            probs = exp_s / exp_s.sum(axis=1, keepdims=True)
            probs[np.arange(m), yb] -= 1.0
            probs /= m  # gradient w.r.t scores

            # backward
            t = 0
            for c in range(C):
                bias, lin, emb = params[c]
                m_bias, v_bias = state[c][0]
                m_lin, v_lin = state[c][1]
                m_emb, v_emb = state[c][2]

                g = probs[:, c]  # (m,)

                # bias
                t += 1
                grad_bias = g.sum()
                m_bias *= BETA1; m_bias += (1 - BETA1) * grad_bias
                v_bias *= BETA2; v_bias += (1 - BETA2) * grad_bias * grad_bias
                bias -= LR * (m_bias / (1 - BETA1 ** t)) / (np.sqrt(v_bias / (1 - BETA2 ** t)) + EPS)

                # linear
                grad_lin = np.zeros_like(lin)
                for j in range(d):
                    v = xb[:, j]
                    np.add.at(grad_lin, j * 256 + v, g)
                grad_lin += L2 * lin
                m_lin *= BETA1; m_lin += (1 - BETA1) * grad_lin
                v_lin *= BETA2; v_lin += (1 - BETA2) * grad_lin * grad_lin
                lin -= LR * (m_lin / (1 - BETA1 ** t)) / (np.sqrt(v_lin / (1 - BETA2 ** t)) + EPS)

                # embedding
                emb = emb.reshape(d, 256, K)
                grad_emb = np.zeros_like(emb)
                for j in range(d):
                    v = xb[:, j]
                    # dL/dE = g[:,None] * (sum_emb[:,c,:] - emb[j,v])
                    diff = sum_emb[:, c] - emb[j, v]  # (m, K)
                    for k in range(K):
                        np.add.at(grad_emb[j, :, k], v, g * diff[:, k])
                grad_emb += L2 * emb
                m_emb *= BETA1; m_emb += (1 - BETA1) * grad_emb
                v_emb *= BETA2; v_emb += (1 - BETA2) * grad_emb * grad_emb
                emb -= LR * (m_emb / (1 - BETA1 ** t)) / (np.sqrt(v_emb / (1 - BETA2 ** t)) + EPS)

    # write weights
    magic = 0x464D5F31  # FM_1
    out = struct.pack("<4i", magic, d, K, C)
    for c in range(C):
        bias, lin, emb = params[c]
        out += struct.pack("<f", bias)
        out += lin.astype("<f4").tobytes()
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x464D5F31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 14 || K != 4 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 16 + (size_t)C * (1 + d * 256 + d * 256 * K) * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *bias = p; p += C;
    const float *lin = p; p += (size_t)C * d * 256;
    const float *emb = p; // C * d * 256 * K

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float sum_emb[2][4], sum_emb_sq[2][4];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float score[2];
        for (int c = 0; c < C; c++) {
            score[c] = bias[c];
            for (int kk = 0; kk < K; kk++) {
                sum_emb[c][kk] = 0.0f;
                sum_emb_sq[c][kk] = 0.0f;
            }
            for (int j = 0; j < d; j++) {
                uint8_t v = xi[j];
                score[c] += lin[c * d * 256 + j * 256 + v];
                const float *e = emb + ((size_t)c * d * 256 + j * 256 + v) * K;
                for (int kk = 0; kk < K; kk++) {
                    float val = e[kk];
                    sum_emb[c][kk] += val;
                    sum_emb_sq[c][kk] += val * val;
                }
            }
            float inter = 0.0f;
            for (int kk = 0; kk < K; kk++) inter += sum_emb[c][kk] * sum_emb[c][kk] - sum_emb_sq[c][kk];
            score[c] += 0.5f * inter;
        }
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```