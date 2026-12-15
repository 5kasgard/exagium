```hypothesis
Factorization Machine (FM) on the 14 raw byte fields with shared k-dim embeddings per field-value.
Adult has strong pairwise interactions (education×occupation, marital-status×sex, hours-per-week×capital-gain)
that linear models miss. FM captures all O(d²) interactions via factorized dot products using the efficient
0.5*(||Σv_i||² - Σ||v_i||²) trick, adding only d×256×k params. With k=8 it should beat label-linear's 0.8524
while staying near its 719 Ir/item (vs label-gbdt's 7570). Failure: if interactions don't help beyond MLP's
learned features, or if overfitting on 26k rows despite L2 regularization.
```
```python
"""Factorization Machine for tabular label tasks: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy. Field-value embeddings (d=14, 256 values each, k=8)
with per-class linear weights. Efficient O(d*k) interaction via 0.5*(||sum||^2 - sum||.||^2). Adam lr=0.03,
L2=1e-4, batch=256, epochs=20. Exports: magic 0x464D3130, d, k, C; float32 bias[C], w[d][256][C], emb[d][256][k]."""
import json, math, struct, sys

import numpy as np

SEED, K, LR, L2, BATCH, EPOCHS = 1, 8, 0.03, 1e-4, 256, 20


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

    # bias[C], w[d,256,C], emb[d,256,K]
    bias = np.zeros(C, np.float32)
    w = (rng.normal(0, 0.01, (d, 256, C)) * 0.01).astype(np.float32)
    emb = (rng.normal(0, 0.01, (d, 256, K)) * 0.01).astype(np.float32)

    # Adam state
    m_bias, v_bias = np.zeros_like(bias), np.zeros_like(bias)
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_emb, v_emb = np.zeros_like(emb), np.zeros_like(emb)
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xi, yy = X[idx], y[idx]
            bsz = len(yy)

            # Linear term: (bsz, C)
            lin = bias[None, :] + np.sum(w[np.arange(d)[None, :], xi[:, :, None], np.arange(C)[None, None, :]], axis=1)

            # Interaction term via FM trick: 0.5 * (||sum_emb||^2 - sum||emb||^2)
            # emb_gathered: (bsz, d, K)
            emb_g = emb[np.arange(d)[None, :], xi[:, :, None], :]  # (bsz, d, K)
            sum_emb = emb_g.sum(axis=1)                            # (bsz, K)
            sum_emb_sq = np.sum(emb_g * emb_g, axis=(1, 2))        # (bsz,)
            inter = 0.5 * (np.sum(sum_emb * sum_emb, axis=1) - sum_emb_sq)  # (bsz,)

            # Logits: (bsz, C)
            logits = lin + inter[:, None]

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yy] -= 1.0
            probs /= bsz  # (bsz, C)

            # Gradients
            g_bias = probs.sum(axis=0)                             # (C,)
            g_w = np.zeros_like(w)
            g_emb = np.zeros_like(emb)

            # Linear weight gradient
            for i in range(bsz):
                for j in range(d):
                    v = xi[i, j]
                    g_w[j, v] += probs[i]

            # Embedding gradient
            # d(inter)/d(emb[j,v]) = sum_emb[i] - emb[j,v]  for each sample i where xi[i,j]==v
            for i in range(bsz):
                for j in range(d):
                    v = xi[i, j]
                    g_emb[j, v] += probs[i].sum() * (sum_emb[i] - emb_g[i, j])

            # L2 regularization
            g_w += L2 * w
            g_emb += L2 * emb

            t += 1
            beta1, beta2, eps = 0.9, 0.999, 1e-8
            # bias
            m_bias = beta1 * m_bias + (1 - beta1) * g_bias
            v_bias = beta2 * v_bias + (1 - beta2) * g_bias * g_bias
            bias -= LR * (m_bias / (1 - beta1 ** t)) / (np.sqrt(v_bias / (1 - beta2 ** t)) + eps)
            # w
            m_w = beta1 * m_w + (1 - beta1) * g_w
            v_w = beta2 * v_w + (1 - beta2) * g_w * g_w
            w -= LR * (m_w / (1 - beta1 ** t)) / (np.sqrt(v_w / (1 - beta2 ** t)) + eps)
            # emb
            m_emb = beta1 * m_emb + (1 - beta1) * g_emb
            v_emb = beta2 * v_emb + (1 - beta2) * g_emb * g_emb
            emb -= LR * (m_emb / (1 - beta1 ** t)) / (np.sqrt(v_emb / (1 - beta2 ** t)) + eps)

    # Write weights
    out = struct.pack("<4i", 0x464D3130, d, K, C)
    out += bias.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: d bytes per record (d=14). Output: 1 byte class index (argmax over C logits).
 * Weights: magic 0x464D3130, int32 d,k,C; float32 bias[C], w[d][256][C], emb[d][256][k]. */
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
    if (nw < 16 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d != 14) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16L + 4L * (C + (long)d * 256 * C + (long)d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *w = bias + C;
    const float *emb = w + (long)d * 256 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_emb = calloc(K, sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // logits = bias
        for (int c = 0; c < C; c++) logits[c] = bias[c];

        // linear term + accumulate embeddings for FM interaction
        memset(sum_emb, 0, K * sizeof(float));
        float sum_emb_sq = 0.0f;

        for (int j = 0; j < d; j++) {
            int v = xi[j];
            const float *w_ptr = w + ((long)j * 256 + v) * C;
            for (int c = 0; c < C; c++) logits[c] += w_ptr[c];

            const float *e_ptr = emb + ((long)j * 256 + v) * K;
            for (int u = 0; u < K; u++) {
                float val = e_ptr[u];
                sum_emb[u] += val;
                sum_emb_sq += val * val;
            }
        }

        // FM interaction: 0.5 * (||sum_emb||^2 - sum_emb_sq)
        float sum_emb_norm_sq = 0.0f;
        for (int u = 0; u < K; u++) sum_emb_norm_sq += sum_emb[u] * sum_emb[u];
        float inter = 0.5f * (sum_emb_norm_sq - sum_emb_sq);
        for (int c = 0; c < C; c++) logits[c] += inter;

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```