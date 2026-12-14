```hypothesis
Family: label-fm (Factorization Machine). Adult's 14 quantized features (256 values each) benefit from pairwise interactions (e.g., education×occupation) which linear models miss. FM learns a rank-8 embedding per feature value, capturing all O(d²) interactions in O(kd) time/space. Train with Adam (lr=1e-2, L2=1e-4) on the full train set after tuning rank on the last 20%. Success: dev accuracy > 0.8524 (label-linear) at < 1500 Ir/item (2× linear cost). Failure: accuracy ≤ linear or cost ≥ 1500 Ir/item.
```
```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Encoding: each of the d=14 bytes is a categorical value 0..255 (255=unseen).
Model: y_c = w0_c + sum_j w_j[x_j]_c + 0.5 * sum_k ( (sum_j V_j[x_j]_kc)^2 - sum_j V_j[x_j]_kc^2 )
Exported: magic 0x464D0001, d, k, C; float32 w0[C], w[d][256][C], V[d][256][k][C] (row-major)."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 256, 300000, 50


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

    # Parameters
    w0 = np.zeros(C, np.float32)
    w = (rng.normal(0, 0.01, (d, 256, C)) * 0.01).astype(np.float32)
    V = (rng.normal(0, 0.01, (d, 256, K, C)) * 0.01).astype(np.float32)

    params = [w0, w, V]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    steps = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    for _ in range(steps):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            m = len(yb)

            # Forward
            S = V[xb].sum(axis=1)                 # (m, K, C)
            Q = (V[xb] ** 2).sum(axis=1)          # (m, K, C)
            inter = 0.5 * ((S ** 2 - Q).sum(axis=1))  # (m, C)
            lin = w[xb].sum(axis=1)               # (m, C)
            scores = w0 + lin + inter             # (m, C)

            # Softmax + cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(m), yb] -= 1.0
            grad_scores = (probs / m).astype(np.float32)  # (m, C)

            # Gradients
            gw0 = grad_scores.sum(axis=0)         # (C,)
            gw = np.zeros_like(w)
            gV = np.zeros_like(V)

            # Linear gradient: each feature j, value v gets grad_scores for samples where xb[:,j]==v
            for j in range(d):
                vals = xb[:, j]
                np.add.at(gw[j], vals, grad_scores)  # (256, C)

            # Interaction gradient: d(inter_c)/dV_jvc = S_c[k] - V_jvc[k]
            # For each sample, feature j, class c, dim k: grad = grad_scores[sample, c] * (S[sample, k, c] - V[j, v, k, c])
            for j in range(d):
                vals = xb[:, j]  # (m,)
                # S is (m, K, C), V_jvc is (m, K, C) via indexing
                V_jvc = V[j, vals]  # (m, K, C)
                # grad_V = grad_scores[:, None, :] * (S - V_jvc)  # (m, K, C)
                grad_V = grad_scores[:, np.newaxis, :] * (S - V_jvc)
                np.add.at(gV[j], vals, grad_V)

            # L2 regularization
            gw += L2 * w
            gV += L2 * V

            grads = [gw0, gw, gV]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m_, v_ = state[i]
                m_ *= 0.9; m_ += 0.1 * gr
                v_ *= 0.999; v_ += 0.001 * gr * gr
                m_hat = m_ / (1 - 0.9 ** t)
                v_hat = v_ / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, k, C; w0[C]; w[d][256][C]; V[d][256][K][C]
    out = struct.pack("<4i", 0x464D0001, d, K, C)
    out += w0.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input: d bytes per record (d=14 for adult). Output: 1 byte class index (argmax).
 * Weights format: int32 magic=0x464D0001, d, k, C; float32 w0[C], w[d][256][C], V[d][256][k][C]. */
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
    if (nw < 16 || hd[0] != 0x464D0001) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d < 1 || d > 256 || k < 1 || k > 64) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 4L * (C + (long)d * 256 * C + (long)d * 256 * k * C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *w0 = (const float *)(hd + 4);
    const float *w = w0 + C;
    const float *V = w + (long)d * 256 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *S = calloc((size_t)k * C, sizeof(float));
    float *Q = calloc((size_t)k * C, sizeof(float));
    float *scores = malloc((size_t)C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }

        // w0
        for (int c = 0; c < C; c++) scores[c] = w0[c];

        // Linear + accumulate S, Q
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *w_jv = w + ((long)j * 256 + v) * C;
            for (int c = 0; c < C; c++) scores[c] += w_jv[c];

            const float *V_jv = V + ((long)j * 256 + v) * k * C;
            for (int c = 0; c < C; c++) {
                const float *V_jvc = V_jv + c * k;
                float *S_c = S + c * k;
                float *Q_c = Q + c * k;
                for (int kk = 0; kk < k; kk++) {
                    float val = V_jvc[kk];
                    S_c[kk] += val;
                    Q_c[kk] += val * val;
                }
            }
        }

        // Interaction term
        for (int c = 0; c < C; c++) {
            float *S_c = S + c * k;
            float *Q_c = Q + c * k;
            float inter = 0.0f;
            for (int kk = 0; kk < k; kk++) {
                float s = S_c[kk];
                inter += 0.5f * (s * s - Q_c[kk]);
                S_c[kk] = 0.0f;  // reset for next sample
                Q_c[kk] = 0.0f;
            }
            scores[c] += inter;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(S); free(Q); free(scores);
    return 0;
}
```