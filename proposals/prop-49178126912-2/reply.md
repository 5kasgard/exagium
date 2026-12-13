```hypothesis
Factorization Machine (FM) with k=8 latent factors models all pairwise feature interactions (e.g., education×occupation, capital-gain×hours) that linear models miss. Tabular data like Adult has strong crossing effects; FM computes them in O(d·k) via (∑v_i)^2 - ∑v_i^2. With k=8 it adds ~200 ops/item over label-linear (vs 3× for MLP16), targeting >0.855 accuracy at <1000 Ir/item. Failure: if ordinal binning already captures interactions, accuracy stays ≤0.8524.
```
```python
"""Factorization Machine (degree-2) for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x464D3132 ("FM12"), d, k, C; float32 bias[C], L[d][256][C], V[d][256][k][C]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 64, 600000, 100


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
    rng = np.random.default_rng(SEED)

    # Parameters: bias[C], L[d,256,C], V[d,256,K,C]
    bias = np.zeros(C, np.float32)
    L = (rng.normal(0, 0.01, (d, 256, C)) * 0.01).astype(np.float32)
    V = (rng.normal(0, 0.01, (d, 256, K, C)) * 0.01).astype(np.float32)
    params = [bias, L, V]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # Forward
            linear = bias + np.sum(L[xb, np.arange(d)[:, None], :], axis=1)  # [bsz, C]
            sum_v = np.zeros((bsz, K, C), np.float32)
            sum_v_sq = np.zeros((bsz, K, C), np.float32)
            for j in range(d):
                v = V[j, xb[:, j]]  # [bsz, K, C]
                sum_v += v
                sum_v_sq += v * v
            interaction = 0.5 * np.sum(sum_v * sum_v - sum_v_sq, axis=1)  # [bsz, C]
            logits = linear + interaction  # [bsz, C]

            # Softmax + gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yb] -= 1.0
            grad_out = probs / bsz  # [bsz, C]

            # Gradients
            g_bias = grad_out.sum(axis=0) + L2 * bias
            g_L = np.zeros_like(L)
            g_V = np.zeros_like(V)

            for j in range(d):
                xj = xb[:, j]
                # Linear gradient
                np.add.at(g_L[j], (xj, slice(None)), grad_out)
                # Factor gradient
                # d(interaction)/dV = (sum_v - v) * grad_out
                # For each sample, each class: sum_v[s,:,c] - v[s,:,c] times grad_out[s,c]
                v_j = V[j, xj]  # [bsz, K, C]
                factor_grad = (sum_v - v_j) * grad_out[:, None, :]  # [bsz, K, C]
                np.add.at(g_V[j], (xj, slice(None), slice(None)), factor_grad)

            g_L += L2 * L
            g_V += L2 * V
            grads = [g_bias, g_L, g_V]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, K, C, bias[C], L[d*256*C], V[d*256*K*C]
    out = struct.pack("<4i", 0x464D3132, d, K, C)
    out += bias.astype("<f4").tobytes()
    out += L.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine (degree-2) inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class index (argmax). */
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
    if (nw < 16 || hd[0] != 0x464D3132) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d < 1 || K < 1) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 4L * (C + (long)d * 256 * C + (long)d * 256 * K * C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *L = bias + C;
    const float *V = L + (long)d * 256 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *score = malloc(sizeof(float) * C);
    float *sum_v = malloc(sizeof(float) * K * C);
    float *sum_v_sq = malloc(sizeof(float) * K * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) {
            score[c] = bias[c];
            for (int f = 0; f < K; f++) {
                sum_v[c * K + f] = 0.0f;
                sum_v_sq[c * K + f] = 0.0f;
            }
        }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *L_jv = L + ((long)j * 256 + v) * C;
            const float *V_jv = V + ((long)j * 256 + v) * K * C;
            for (int c = 0; c < C; c++) {
                score[c] += L_jv[c];
                for (int f = 0; f < K; f++) {
                    float val = V_jv[c * K + f];
                    sum_v[c * K + f] += val;
                    sum_v_sq[c * K + f] += val * val;
                }
            }
        }

        for (int c = 0; c < C; c++) {
            float inter = 0.0f;
            for (int f = 0; f < K; f++) {
                float sv = sum_v[c * K + f];
                inter += sv * sv - sum_v_sq[c * K + f];
            }
            score[c] += 0.5f * inter;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```