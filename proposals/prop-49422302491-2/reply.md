```hypothesis
Factorization Machine (FM) with k=8 shared factors and class-specific output weights captures pairwise feature interactions (e.g., education×occupation) critical for tabular data, while adding only O(d*k) inference cost. Trained with the same Adam protocol as label-linear, it should exceed 0.8524 dev accuracy at ~1000 Ir/item. Failure: dev accuracy ≤0.8524 or Ir/item ≥2000.
```
```python
"""Factorization Machine family for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Encoding: ordinal z-scored, categorical one-hot over training values (like label-linear).
FM: logit_c = linear_c + Σ_f W_out[c,f] * 0.5[(Σ_j v_{j,x_j,f})^2 - Σ_j v_{j,x_j,f}^2].
Exported as per-byte lookup tables: magic 0x464D31, d, k, C; float32 T_lin[d][256][C], b[C],
T_fac[d][256][k], W_out[C][k]."""
import json, math, struct, sys

import numpy as np

K = 8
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
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # Build encoders per feature
    enc = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)))
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)

    # Concatenated design matrix
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    n, Ktot = Z.shape
    Z_sq = Z * Z

    # Parameters
    W_lin = (rng.uniform(-1, 1, (Ktot, C)) * math.sqrt(6.0 / Ktot)).astype(np.float32)
    b = np.zeros(C, np.float32)
    W_fac = (rng.uniform(-1, 1, (Ktot, K)) * math.sqrt(6.0 / Ktot)).astype(np.float32)
    W_out = (rng.uniform(-1, 1, (C, K)) * math.sqrt(6.0 / K)).astype(np.float32)

    params = [W_lin, b, W_fac, W_out]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    y_onehot = np.zeros((n, C), np.float32)
    y_onehot[np.arange(n), y] = 1.0

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, z_sq, yy = Z[idx], Z_sq[idx], y_onehot[idx]

            # Forward
            lin = z @ W_lin + b
            sum_f = z @ W_fac
            sum_sq_f = z_sq @ (W_fac * W_fac)
            p_f = 0.5 * (sum_f * sum_f - sum_sq_f)
            inter = p_f @ W_out.T
            logits = lin + inter

            # Softmax cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            dlogits = (probs - yy) / len(idx)

            # Gradients
            dW_lin = z.T @ dlogits + L2 * W_lin
            db = dlogits.sum(0)
            dW_out = p_f.T @ dlogits + L2 * W_out
            dp_f = dlogits @ W_out
            dsum_f = dp_f * sum_f
            dsum_sq_f = -0.5 * dp_f
            dW_fac = z.T @ dsum_f + z_sq.T @ (2.0 * W_fac * dsum_sq_f) + L2 * W_fac

            grads = [dW_lin, db, dW_fac, dW_out]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Export per-byte lookup tables
    off = 0
    T_lin_list, T_fac_list = [], []
    for E in enc:
        sz = E.shape[1]
        T_lin_list.append((E.astype(np.float32) @ W_lin[off:off + sz]).astype(np.float32))
        T_fac_list.append((E.astype(np.float32) @ W_fac[off:off + sz]).astype(np.float32))
        off += sz

    T_lin = np.stack(T_lin_list)  # d, 256, C
    T_fac = np.stack(T_fac_list)  # d, 256, k
    d = len(enc)

    magic = 0x464D31
    out = struct.pack("<4i", magic, d, K, C)
    out += T_lin.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    out += T_fac.astype("<f4").tobytes()
    out += W_out.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte (class index). */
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
    if (nw < 16 || hd[0] != 0x464D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || K < 1 || K > 64) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * C + C + (long)d * 256 * K + (long)C * K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *T_lin = p; p += (long)d * 256 * C;
    const float *b = p; p += C;
    const float *T_fac = p; p += (long)d * 256 * K;
    const float *W_out = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc_lin = malloc(sizeof(float) * C);
    float *sum_f = malloc(sizeof(float) * K);
    float *sum_sq_f = malloc(sizeof(float) * K);
    float *p_f = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) acc_lin[c] = b[c];
        for (int f = 0; f < K; f++) { sum_f[f] = 0.0f; sum_sq_f[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *lin_row = T_lin + ((long)j * 256 + v) * C;
            for (int c = 0; c < C; c++) acc_lin[c] += lin_row[c];
            const float *fac_row = T_fac + ((long)j * 256 + v) * K;
            for (int f = 0; f < K; f++) {
                float val = fac_row[f];
                sum_f[f] += val;
                sum_sq_f[f] += val * val;
            }
        }

        for (int f = 0; f < K; f++) {
            p_f[f] = 0.5f * (sum_f[f] * sum_f[f] - sum_sq_f[f]);
        }

        for (int c = 0; c < C; c++) {
            float s = acc_lin[c];
            const float *wout = W_out + (long)c * K;
            for (int f = 0; f < K; f++) s += wout[f] * p_f[f];
            scores[c] = s;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```