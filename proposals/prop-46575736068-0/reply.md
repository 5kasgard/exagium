```hypothesis
Factorization Machine (label-fm) with rank-8 class-specific factors captures feature interactions in Adult data (e.g., education×occupation, marital-status×relationship) that linear models miss, boosting accuracy to ~0.86+ with only ~2× linear's inference cost (O(d·k·C) vs O(d·C)). Failure would be dev accuracy ≤0.853 or Ir/item >1500.
```
```python
"""Factorization Machine family for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Encoding: ordinal z-scored, categorical one-hot over training values (like label-linear).
Model: linear + FM (rank k=8 per class). Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights: magic 0x464D3131, d, k, C; T_lin[d][256][C]; T_fac[d][256][C*k]; b_lin[C] (all float32 LE)."""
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

    # Build encoders per column (same as label-linear)
    enc = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])          # (256, 1)
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), dtype=np.float64)
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)                                             # (256, n_vals)

    # Concatenated feature matrix Z (n, n_feat)
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    n, n_feat = Z.shape

    # Parameters: W_lin (n_feat, C), V (n_feat, K, C), b_lin (C,)
    W_lin = np.zeros((n_feat, C), np.float32)
    V = (rng.uniform(-1, 1, (n_feat, K, C)) * math.sqrt(6.0 / n_feat)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)
    params = [W_lin, V, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(scores, yy):
        S = scores - scores.max(axis=1, keepdims=True)
        P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)          # (B, C)

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]                       # (B, n_feat), (B,)
            B = len(idx)

            # Forward
            linear = z @ W_lin + b_lin                    # (B, C)
            fm = np.zeros((B, C), np.float32)
            for c in range(C):
                Vc = V[:, :, c]                           # (n_feat, K)
                s = z @ Vc                                # (B, K)
                sq = (z * z) @ (Vc * Vc)                  # (B, K)
                fm[:, c] = 0.5 * np.sum(s * s - sq, axis=1)
            scores = linear + fm

            g = softmax_grad(scores, yy)                  # (B, C)

            # Gradients
            grad_W = z.T @ g + L2 * W_lin                 # (n_feat, C)
            grad_b = g.sum(0)                             # (C,)
            grad_V = np.zeros_like(V)                     # (n_feat, K, C)
            for c in range(C):
                gc = g[:, c:c+1]                          # (B, 1)
                Vc = V[:, :, c]                           # (n_feat, K)
                sc = z @ Vc                               # (B, K)
                # term1 = (gc * z).T @ sc  -> (n_feat, K)
                term1 = (gc * z).T @ sc
                # term2 = Vc * sum_i gc_i * z_i^2
                sum_g_z2 = (gc * (z * z)).sum(0)          # (n_feat,)
                term2 = Vc * sum_g_z2[:, None]
                grad_V[:, :, c] = term1 - term2 + L2 * Vc

            grads = [grad_W, grad_V, grad_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Build lookup tables T_lin[d][256][C], T_fac[d][256][C*K]
    T_lin_list, T_fac_list = [], []
    off = 0
    for j, E in enumerate(enc):
        n_j = E.shape[1]
        # Linear part
        T_lin_list.append((E.astype(np.float32) @ W_lin[off:off + n_j]).astype(np.float32))  # (256, C)
        # Factor part: for each class, (256, K)
        fac_j = np.zeros((256, C * K), np.float32)
        for c in range(C):
            fac_j[:, c*K:(c+1)*K] = (E.astype(np.float32) @ V[off:off + n_j, :, c]).astype(np.float32)
        T_fac_list.append(fac_j)
        off += n_j

    T_lin = np.stack(T_lin_list)      # (d, 256, C)
    T_fac = np.stack(T_fac_list)      # (d, 256, C*K)

    # Write weights
    magic, d = 0x464D3131, X.shape[1]
    hdr = struct.pack("<4i", magic, d, K, C)
    out = hdr + T_lin.astype("<f4").tobytes() + T_fac.astype("<f4").tobytes() + b_lin.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine (linear + rank-K per class) for label tasks.
 * ./infer weights.bin in.rec N
 * Input record: d bytes. Output: 1 byte class (argmax).
 * Weights format: magic 0x464D3131, d, K, C; T_lin[d][256][C]; T_fac[d][256][C*K]; b_lin[C] (float32 LE). */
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
    if (nw < 16 || hd[0] != 0x464D3131) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || K < 1 || K > 64) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * C + (long)d * 256 * C * K + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *T_lin = (const float *)(hd + 4);
    const float *T_fac = T_lin + (long)d * 256 * C;
    const float *b_lin = T_fac + (long)d * 256 * C * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *lin_acc = malloc(sizeof(float) * C);
    float *fac_sum = malloc(sizeof(float) * C * K);
    float *fac_sq  = malloc(sizeof(float) * C * K);
    float *scores  = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) lin_acc[c] = b_lin[c];
        for (int c = 0; c < C; c++) for (int f = 0; f < K; f++) {
            fac_sum[c*K + f] = 0.0f;
            fac_sq[c*K + f]  = 0.0f;
        }

        for (int j = 0; j < d; j++) {
            const float *tl = T_lin + ((long)j * 256 + xi[j]) * C;
            const float *tf = T_fac + ((long)j * 256 + xi[j]) * C * K;
            for (int c = 0; c < C; c++) lin_acc[c] += tl[c];
            for (int c = 0; c < C; c++) for (int f = 0; f < K; f++) {
                float v = tf[c*K + f];
                fac_sum[c*K + f] += v;
                fac_sq[c*K + f]  += v * v;
            }
        }

        for (int c = 0; c < C; c++) {
            float fm = 0.0f;
            for (int f = 0; f < K; f++) {
                float s = fac_sum[c*K + f];
                fm += 0.5f * (s * s - fac_sq[c*K + f]);
            }
            scores[c] = lin_acc[c] + fm;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```