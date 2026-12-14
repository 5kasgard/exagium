```hypothesis
Factorization Machine (FM) with one-hot encoded features (14 fields, 256 values each) and embedding dimension k=8.
Captures pairwise feature interactions via low-rank embeddings, which often boosts accuracy on tabular data with categorical features over pure linear models.
If dev accuracy does not exceed label-linear (0.8524), the interactions are either not predictive or the model overfits the training split.
```

```python
"""Factorization Machine for tabular label tasks: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy. Encodes each of the d=14 bytes as a field with 256 values.
FM: logit = w0 + sum_j w_{j,x_j} + 0.5 * sum_f ( (sum_j V_{j,x_j,f})^2 - sum_j V_{j,x_j,f}^2 ).
Adam lr=1e-2, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)). k=8.
Weights: magic 0x464D3130, d, k, C=2; float32 w0, w[d*256], V[d*256*k]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 64, 600000, 100
MAGIC = 0x464D3130  # "FM10"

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
    assert C == 2
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Parameters: w0 (scalar), w (d,256), V (d,256,K)
    w0 = np.array(0.0, dtype=np.float32)
    w = np.zeros((d, 256), dtype=np.float32)
    V = rng.uniform(-0.01, 0.01, (d, 256, K)).astype(np.float32)

    params = [w0, w, V]
    shapes = [p.shape for p in params]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = len(idx)

            # Forward
            logit = np.full(B, w0, dtype=np.float32)
            sum_v = np.zeros((B, K), dtype=np.float32)
            sum_sq_v = np.zeros((B, K), dtype=np.float32)
            for j in range(d):
                v = xb[:, j]                     # (B,)
                logit += w[j, v]
                Vj = V[j, v]                     # (B, K)
                sum_v += Vj
                sum_sq_v += Vj * Vj
            inter = 0.5 * np.sum(sum_v * sum_v - sum_sq_v, axis=1)
            logit += inter

            # Logistic loss gradient
            prob = 1.0 / (1.0 + np.exp(-logit))
            g = (prob - yb).astype(np.float32)   # (B,)

            # Gradients
            gw0 = g.mean()
            gw = np.zeros_like(w)
            gV = np.zeros_like(V)
            for j in range(d):
                v = xb[:, j]
                # linear weight gradient
                for val in range(256):
                    mask = (v == val)
                    if np.any(mask):
                        gw[j, val] = g[mask].mean()
                # embedding gradient: dlogit/dV_{j,val,f} = g * (sum_v_f - V_{j,val,f})
                Vj = V[j, v]                     # (B, K)
                # sum_v is (B, K), Vj is (B, K)
                gVj = g[:, None] * (sum_v - Vj)  # (B, K)
                for val in range(256):
                    mask = (v == val)
                    if np.any(mask):
                        gV[j, val] = gVj[mask].mean(axis=0)

            # L2 regularization on w and V (not on w0)
            gw += L2 * w
            gV += L2 * V

            grads = [np.array(gw0, dtype=np.float32), gw, gV]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    out = struct.pack("<4i", MAGIC, d, K, C)
    out += w0.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: one byte class (0 or 1). */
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
    if (nw < 16 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d <= 0 || K <= 0) { fprintf(stderr, "bad header values\n"); return 3; }

    // Expected size: 16 (header) + 4 (w0) + 4*d*256 (w) + 4*d*256*K (V)
    long expected = 16L + 4L + 4L * d * 256L + 4L * d * 256L * K;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *w = p + 1;
    const float *V = w + (long)d * 256L;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = (float *)malloc(sizeof(float) * K);
    float *sum_sq_v = (float *)malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float logit = w0;
        for (int f = 0; f < K; f++) { sum_v[f] = 0.0f; sum_sq_v[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            long idx = (long)j * 256 + v;
            logit += w[idx];
            const float *Vj = V + (long)idx * K;
            for (int f = 0; f < K; f++) {
                float emb = Vj[f];
                sum_v[f] += emb;
                sum_sq_v[f] += emb * emb;
            }
        }

        float inter = 0.0f;
        for (int f = 0; f < K; f++) inter += sum_v[f] * sum_v[f] - sum_sq_v[f];
        logit += 0.5f * inter;

        unsigned char cls = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }

    free(sum_v);
    free(sum_sq_v);
    return 0;
}
```