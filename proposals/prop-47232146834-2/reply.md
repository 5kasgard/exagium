```hypothesis
Family: label-fm (Factorization Machine with k=4 factors).
Why: FMs capture pairwise feature interactions via low-rank embeddings, ideal for tabular data with many categorical features (8/14 columns). The Adult dataset's quantile-binned ordinal and categorical columns benefit from learned interactions (e.g., education×occupation, capital-gain×hours).
Failure: If dev accuracy ≤0.8524 (label-linear) or Ir/item >2000 (exceeds label-mlp16 cost without accuracy gain).
```
```python
"""Factorization Machine for tabular label tasks: ./train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy. Encodes all 256 values per feature as categorical.
FM: logit_c = w0_c + sum_j w_c[j][x_j] + sum_f u_c[f] * 0.5*( (sum_j V[j][x_j][f])^2 - sum_j V[j][x_j][f]^2 ).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)). k=4 factors.
Weights: magic 0x464D4C31, d, k, C; float32 w0[C], w[C][d][256], V[d][256][k], u[C][k]."""
import json, math, struct, sys

import numpy as np

K = 4
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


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
    # Parameters
    w0 = np.zeros(C, np.float32)
    w = (rng.normal(0, 0.01, (C, d, 256))).astype(np.float32)
    V = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)
    u = (rng.normal(0, 0.01, (C, K))).astype(np.float32)
    params = [w0, w, V, u]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = xb.shape[0]

            # Forward
            linear = w0.copy() + np.sum(w[:, np.arange(d), xb.T], axis=2).T  # (bsz, C)
            S = np.zeros((bsz, K), np.float32)
            S2 = np.zeros((bsz, K), np.float32)
            for j in range(d):
                v = xb[:, j]
                S += V[j, v]
                S2 += V[j, v] * V[j, v]
            inter = 0.5 * (S * S - S2)  # (bsz, K)
            logits = linear + inter @ u.T  # (bsz, C)

            # Softmax + gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yb] -= 1.0
            dlogits = probs / bsz  # (bsz, C)

            # Gradients
            gw0 = dlogits.sum(axis=0)  # (C,)
            gw = np.zeros_like(w)
            for j in range(d):
                v = xb[:, j]
                for c in range(C):
                    gw[c, j, v] += dlogits[:, c]
            gu = inter.T @ dlogits  # (K, C) -> (C, K)
            gV = np.zeros_like(V)
            # dL/dV[j,v,f] = sum_b (S[b,f] - V[j,v,f]) * sum_c dlogits[b,c] * u[c,f]
            # Vectorized over batch and factors
            for j in range(d):
                v = xb[:, j]
                for f in range(K):
                    coeff = S[:, f] - V[j, v, f]  # (bsz,)
                    weighted = coeff[:, None] * dlogits  # (bsz, C)
                    gV[j, v, f] = (weighted * u[:, f]).sum(axis=0).sum()  # sum over c and b

            grads = [gw0, gw, gV, gu.T]  # gu.T to match u shape (C,K)

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * (m_hat / (np.sqrt(v_hat) + 1e-8) + L2 * p)

    # Pack weights
    out = struct.pack("<4i", 0x464D4C31, d, K, C)
    out += w0.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    out += u.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class (argmax).
 * Weights: magic 0x464D4C31, d, k, C; float32 w0[C], w[C][d][256], V[d][256][k], u[C][k]. */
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || K < 1 || K > 64 || d < 1 || d > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 4L * (C + (long)C * d * 256 + (long)d * 256 * K + (long)C * K);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *w0 = p; p += C;
    const float *w = p; p += (long)C * d * 256;
    const float *V = p; p += (long)d * 256 * K;
    const float *u = p; /* p += (long)C * K; */

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *S = calloc(K, sizeof(float));
    float *S2 = calloc(K, sizeof(float));
    float *inter = calloc(K, sizeof(float));
    float *logits = calloc(C, sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* linear part */
        for (int c = 0; c < C; c++) logits[c] = w0[c];
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *wj = w + ((long)j * 256 + v) * C;
            for (int c = 0; c < C; c++) logits[c] += wj[c];
        }

        /* FM interaction */
        for (int f = 0; f < K; f++) { S[f] = 0.0f; S2[f] = 0.0f; }
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *Vj = V + ((long)j * 256 + v) * K;
            for (int f = 0; f < K; f++) {
                float val = Vj[f];
                S[f] += val;
                S2[f] += val * val;
            }
        }
        for (int f = 0; f < K; f++) inter[f] = 0.5f * (S[f] * S[f] - S2[f]);
        for (int c = 0; c < C; c++) {
            const float *uc = u + (long)c * K;
            float sum = 0.0f;
            for (int f = 0; f < K; f++) sum += uc[f] * inter[f];
            logits[c] += sum;
        }

        /* argmax */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```