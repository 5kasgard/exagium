```hypothesis
Family: label-fm-adj (Factorization Machine with adjacent-pixel interactions).
Exploits 8x8 spatial structure via factorized pairwise terms for 112 adjacent pixel pairs,
plus per-position main effects. Should capture local stroke patterns better than linear (0.9613)
at similar cost (~10K instr/item vs 5K), beating gbdt (0.9791).
Failure: if accuracy < 0.975 or instructions > 20K.
```
```python
"""label-fm-adj: Factorization Machine with adjacent-pixel interactions for 8x8 vision.
python3 -s -P train.py card.json train.in train.key weights.bin
Per-position main effects M[d][256][W] + factorized adjacent pairs U[d][256][W], V[d][256][W]
(R=W). 112 fixed adjacent pairs (horizontal + vertical). Adam lr 3e-3, L2 1e-4, batch 64.
Exported: magic 0x464D4144, d, W, C, num_pairs; float32 M[d][256][W], U[d][256][W], V[d][256][W],
b1[W], W2[W][C], b2[C]; then pairs as uint16[j][k]."""
import json, math, struct, sys

import numpy as np

W = 12
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100

# 8x8 adjacent pairs: horizontal (i,j)-(i,j+1) and vertical (i,j)-(i+1,j)
PAIRS = []
for i in range(8):
    for j in range(7):
        PAIRS.append((i*8 + j, i*8 + j + 1))  # horizontal
for i in range(7):
    for j in range(8):
        PAIRS.append((i*8 + j, (i+1)*8 + j))  # vertical
NUM_PAIRS = len(PAIRS)  # 112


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
    d = card["input"]["bytes"]
    assert d == 64
    rng = np.random.default_rng(SEED)

    # Encoding: ordinal z-scored per position (same as label-linear)
    enc = []
    for j in range(d):
        v = X[:, j].astype(np.float64)
        mu, sd = v.mean(), v.std() or 1.0
        enc.append(((np.arange(256) - mu) / sd)[:, None])  # (256, 1)
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)  # (n, d)

    n = X.shape[0]
    # Parameters: M, U, V each (d, 256, W); b1 (W); W2 (W, C); b2 (C)
    M = (rng.uniform(-1, 1, (d, 256, W)) * math.sqrt(6.0 / (256 * W))).astype(np.float32)
    U = (rng.uniform(-1, 1, (d, 256, W)) * math.sqrt(6.0 / (256 * W))).astype(np.float32)
    V = (rng.uniform(-1, 1, (d, 256, W)) * math.sqrt(6.0 / (256 * W))).astype(np.float32)
    b1 = np.zeros(W, np.float32)
    W2 = (rng.uniform(-1, 1, (W, C)) * math.sqrt(6.0 / W)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [M, U, V, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Pair indices for vectorized gathering
    pair_j = np.array([p[0] for p in PAIRS], dtype=np.int32)
    pair_k = np.array([p[1] for p in PAIRS], dtype=np.int32)

    def sg(S):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]  # z: (B, d) - but z is already encoded per-position scalars
            # Actually z is (B, d) with z[b,j] = enc[j][X[b,j]]
            # We need to compute: main = sum_j M[j, x_j]  -> (B, W)
            # pairwise = sum_(j,k) U[j,x_j] * V[k,x_k]  -> (B, W)
            # We'll do this by gathering

            B = len(idx)
            x_batch = X[idx]  # (B, d) uint8

            # Main effects: for each position j, add M[j, x_j] 
            # Vectorized: M[x_batch, j] doesn't work directly. Use advanced indexing.
            # M shape (d, 256, W). We want M[j, x_batch[:,j]] for each j.
            # Stack: for j in range(d): main += M[j, x_batch[:,j]]
            main = np.zeros((B, W), np.float32)
            for j in range(d):
                main += M[j, x_batch[:, j]]

            # Pairwise effects
            pair = np.zeros((B, W), np.float32)
            for (j, k) in PAIRS:
                u = U[j, x_batch[:, j]]  # (B, W)
                v = V[k, x_batch[:, k]]  # (B, W)
                pair += u * v

            h = main + pair + b1  # (B, W)
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2  # (B, C)
            g = sg(logits)  # (B, C)

            # Backprop
            # dlogits = g
            # dW2 = h_relu.T @ g + L2 * W2
            # db2 = g.sum(0)
            # dh_relu = g @ W2.T
            # dh = dh_relu * (h > 0)
            # db1 = dh.sum(0)
            # dmain = dh, dpair = dh
            # For each j: dM[j, x_j] += dmain
            # For each pair (j,k): dU[j, x_j] += dpair * V[k, x_k], dV[k, x_k] += dpair * U[j, x_j]
            dW2 = h_relu.T @ g + L2 * W2
            db2 = g.sum(0)
            dh_relu = g @ W2.T
            dh = dh_relu * (h > 0)
            db1 = dh.sum(0)

            dM = np.zeros_like(M)
            dU = np.zeros_like(U)
            dV = np.zeros_like(V)

            # Main effects gradients
            for j in range(d):
                xj = x_batch[:, j]
                # Scatter-add: dM[j, xj] += dh
                for b in range(B):
                    dM[j, xj[b]] += dh[b]
                dM[j] += L2 * M[j]

            # Pairwise gradients
            for (j, k) in PAIRS:
                xj = x_batch[:, j]
                xk = x_batch[:, k]
                u = U[j, xj]
                v = V[k, xk]
                for b in range(B):
                    dU[j, xj[b]] += dh[b] * v[b]
                    dV[k, xk[b]] += dh[b] * u[b]
                dU[j] += L2 * U[j]
                dV[k] += L2 * V[k]

            grads = [dM, dU, dV, db1, dW2, db2]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Export weights
    # Magic, d, W, C, num_pairs
    out = struct.pack("<5i", 0x464D4144, d, W, C, NUM_PAIRS)
    # M, U, V as flat float32 (d*256*W each)
    out += M.astype("<f4").tobytes()
    out += U.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    # Pairs as uint16 (2 * NUM_PAIRS)
    pairs_flat = np.array(PAIRS, dtype=np.uint16).flatten()
    out += pairs_flat.astype("<H").tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-fm-adj: Factorization Machine with adjacent-pixel interactions.
 * ./infer weights.bin in.rec N
 * Weights: magic 0x464D4144, d, W, C, num_pairs; M[d][256][W], U[d][256][W], V[d][256][W],
 * b1[W], W2[W][C], b2[C], pairs[num_pairs][2] (uint16). */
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x464D4144) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], W = hd[2], C = hd[3], num_pairs = hd[4];
    if (d != 64 || C < 1 || C > 256 || W < 1 || W > 256 || num_pairs != 112) {
        fprintf(stderr, "bad weights dims\n"); return 3;
    }
    long expected = 20L
        + 3L * d * 256L * W * 4L   /* M, U, V */
        + W * 4L                   /* b1 */
        + W * C * 4L               /* W2 */
        + C * 4L                   /* b2 */
        + 2L * num_pairs * 2L;     /* pairs uint16 */
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *M = (const float *)(wb + 20);
    const float *U = M + (long)d * 256 * W;
    const float *V = U + (long)d * 256 * W;
    const float *b1 = V + (long)d * 256 * W;
    const float *W2 = b1 + W;
    const float *b2 = W2 + (long)W * C;
    const uint16_t *pairs = (const uint16_t *)(b2 + C);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * W);
    float *sc = malloc(sizeof(float) * C);
    if (!acc || !sc) { fprintf(stderr, "oom\n"); exit(3); }

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* Main effects */
        for (int w = 0; w < W; w++) acc[w] = b1[w];
        for (int j = 0; j < d; j++) {
            const float *m = M + ((long)j * 256 + xi[j]) * W;
            for (int w = 0; w < W; w++) acc[w] += m[w];
        }

        /* Pairwise effects */
        for (int p = 0; p < num_pairs; p++) {
            int j = pairs[2*p];
            int k = pairs[2*p + 1];
            const float *u = U + ((long)j * 256 + xi[j]) * W;
            const float *v = V + ((long)k * 256 + xi[k]) * W;
            for (int w = 0; w < W; w++) acc[w] += u[w] * v[w];
        }

        /* ReLU + output */
        for (int c = 0; c < C; c++) sc[c] = b2[c];
        for (int w = 0; w < W; w++) {
            float h = acc[w] > 0.0f ? acc[w] : 0.0f;
            if (h != 0.0f) {
                const float *w2 = W2 + (long)w * C;
                for (int c = 0; c < C; c++) sc[c] += h * w2[c];
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```