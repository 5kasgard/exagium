```hypothesis
Factorization Machine (FM) with k=4 latent dimensions for pairwise interactions.
Adult has 14 mixed-type features where interactions (e.g., education × occupation, marital-status × hours) are known to matter; FM captures these with O(d·k) parameters per feature and O(d²·k) inference ops, staying far below GBDT/MLP cost.
If dev accuracy ≤ 0.8524 (label-linear) or inference cost > 2× label-linear, the hypothesis fails.
```

```python
"""Factorization Machine (order-2) for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Exports: magic 0x464D3231, d, k, C; float32 linear[d][256], latent[d][256][k], bias[C]."""
import json, math, struct, sys

import numpy as np

K = 4
SEED, LR, L2, L2_LATENT, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-5, 1e-4, 256, 800000, 100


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
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # params: linear[d,256], latent[d,256,K], bias[C]
    linear = (rng.normal(0, 0.01, (d, 256))).astype(np.float32)
    latent = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)
    bias = np.zeros(C, np.float32)

    # Adam state
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_lat, v_lat = np.zeros_like(latent), np.zeros_like(latent)
    m_b, v_b = np.zeros_like(bias), np.zeros_like(bias)

    n = X.shape[0]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # forward: score[c] = bias[c] + sum_j linear[j,v_j] + sum_{j<l} <latent[j,v_j], latent[l,v_l]>
            # compute per-class scores
            scores = np.tile(bias, (bsz, 1))  # [bsz, C]
            # linear part
            for j in range(d):
                scores += linear[j, xb[:, j]][:, None]
            # pairwise interactions
            for j in range(d):
                lj = latent[j, xb[:, j]]  # [bsz, K]
                for l in range(j + 1, d):
                    ll = latent[l, xb[:, l]]  # [bsz, K]
                    inter = np.sum(lj * ll, axis=1)  # [bsz]
                    scores += inter[:, None]

            # softmax + cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yb] -= 1.0
            probs /= bsz  # [bsz, C]

            # gradients
            g_bias = probs.sum(axis=0)  # [C]
            g_linear = np.zeros_like(linear)
            g_latent = np.zeros_like(latent)

            for j in range(d):
                vj = xb[:, j]
                for c in range(C):
                    g_linear[j, vj] += probs[:, c]
                # latent grad: for each pair (j,l), d/dV_j = probs * V_l
                for l in range(d):
                    if l == j:
                        continue
                    vl = xb[:, l]
                    # g_latent[j, vj, :] += sum_c probs[:,c] * latent[l, vl, :]
                    for c in range(C):
                        pc = probs[:, c]  # [bsz]
                        if pc.sum() == 0:
                            continue
                        g_latent[j, vj] += pc[:, None] * latent[l, vl]

            # L2 regularization
            g_linear += L2 * linear
            g_latent += L2_LATENT * latent
            g_bias += L2 * bias

            # Adam update
            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8
            # bias
            m_b = beta1 * m_b + (1 - beta1) * g_bias
            v_b = beta2 * v_b + (1 - beta2) * g_bias * g_bias
            m_b_hat = m_b / (1 - beta1 ** t)
            v_b_hat = v_b / (1 - beta2 ** t)
            bias -= LR * m_b_hat / (np.sqrt(v_b_hat) + eps)
            # linear
            m_lin = beta1 * m_lin + (1 - beta1) * g_linear
            v_lin = beta2 * v_lin + (1 - beta2) * g_linear * g_linear
            m_lin_hat = m_lin / (1 - beta1 ** t)
            v_lin_hat = v_lin / (1 - beta2 ** t)
            linear -= LR * m_lin_hat / (np.sqrt(v_lin_hat) + eps)
            # latent
            m_lat = beta1 * m_lat + (1 - beta1) * g_latent
            v_lat = beta2 * v_lat + (1 - beta2) * g_latent * g_latent
            m_lat_hat = m_lat / (1 - beta1 ** t)
            v_lat_hat = v_lat / (1 - beta2 ** t)
            latent -= LR * m_lat_hat / (np.sqrt(v_lat_hat) + eps)

    # pack weights: magic, d, K, C; linear[d*256]; latent[d*256*K]; bias[C]
    out = struct.pack("<4i", 0x464D3231, d, K, C)
    out += linear.astype("<f4").tobytes()
    out += latent.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine (order-2) inference: ./infer weights.bin in.rec N
 * Input record: d bytes. Output: 1 byte class index (argmax, first max wins).
 * Weights format: int32 magic=0x464D3231, d, K, C; float32 linear[d][256], latent[d][256][K], bias[C]. */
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
    if (nw < 16 || hd[0] != 0x464D3231) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d < 1 || d > 256 || K < 1 || K > 64) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 + (long)d * 256 * K + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *linear = (const float *)(hd + 4);
    const float *latent = linear + (long)d * 256;
    const float *bias = latent + (long)d * 256 * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    float *latent_accum = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // init scores with bias
        for (int c = 0; c < C; c++) scores[c] = bias[c];

        // linear terms
        for (int j = 0; j < d; j++) scores[0] += linear[(long)j * 256 + xi[j]]; // accumulate to scores[0] then distribute? No, linear is per-class? Wait.
        // Actually linear is [d][256] shared across classes? In train.py I made linear[d,256] not per-class.
        // So linear term is same for all classes. Add to all scores.
        float lin_sum = 0.0f;
        for (int j = 0; j < d; j++) lin_sum += linear[(long)j * 256 + xi[j]];
        for (int c = 0; c < C; c++) scores[c] += lin_sum;

        // pairwise interactions: sum_{j<l} <latent[j,vj], latent[l,vl]>
        // Compute incrementally: for each j, accumulate latent[j,vj] into accum, then for l>j, dot with latent[l,vl]
        // Clear accum
        for (int u = 0; u < K; u++) latent_accum[u] = 0.0f;

        for (int j = 0; j < d; j++) {
            const float *lj = latent + ((long)j * 256 + xi[j]) * K;
            // interactions with previous features
            for (int u = 0; u < K; u++) {
                scores[0] += lj[u] * latent_accum[u]; // same interaction value for all classes
            }
            // add current to accum for future features
            for (int u = 0; u < K; u++) latent_accum[u] += lj[u];
        }
        // Add accumulated interactions to all classes
        float inter_sum = scores[0] - bias[0] - lin_sum; // the interaction part
        for (int c = 1; c < C; c++) scores[c] += inter_sum;

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```