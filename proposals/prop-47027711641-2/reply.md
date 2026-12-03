```hypothesis
Family: label-fm (Field-aware Factorization Machine). It captures pairwise feature interactions via field-specific embeddings, crucial for tabular data like Adult (e.g., education×occupation). With K=4 embeddings, it adds ~12K params over linear but computes in O(F²K) per item (F=14 fields). Should beat label-linear (0.8524) by modeling interactions; if it doesn't, interactions are not predictive or K is too small.
```
```python
"""Field-aware Factorization Machine for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Encoding: ordinal z-scored, categorical one-hot over training values (255=unseen).
Per-field (14) embeddings of size K=4 for pairwise interactions. Adam lr=3e-3, L2=1e-4.
Exports: magic 0x46464D31, F, K, C; float32 w0[C], lin_table[F][256][C], fm_table[F][256][F][K][C]."""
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
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = card["input"]["bytes"]  # 14 fields
    types = card["input"]["types"]

    # Build encodings per field and track expanded feature indices
    enc = []           # list of (256, num_expanded) float64
    field_sizes = []   # num expanded per field
    for j, t in enumerate(types):
        v = X_raw[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])
            field_sizes.append(1)
        else:
            vals = np.unique(X_raw[:, j])
            E = np.zeros((256, len(vals))); E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
            field_sizes.append(len(vals))

    d = sum(field_sizes)
    # Expanded feature matrix
    Z = np.concatenate([E[X_raw[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    n = Z.shape[0]

    rng = np.random.default_rng(SEED)

    # Parameters: w0[C], w[d,C], V[d,F,K,C]
    w0 = np.zeros(C, np.float32)
    w = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
    V = (rng.uniform(-1, 1, (d, F, K, C)) * math.sqrt(6.0 / (d * F))).astype(np.float32)

    params = [w0, w, V]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    # Field index ranges in expanded space
    field_idx = []
    off = 0
    for sz in field_sizes:
        field_idx.append(np.arange(off, off + sz, dtype=np.int32))
        off += sz

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            bsz = len(idx)

            # Forward
            scores = w0 + z @ w  # (bsz, C)

            # field_vec[f, g, k, c] = sum_{i in field f} z_i * V[i, g, k, c]
            field_vec = np.zeros((F, F, K, C), np.float32)
            for f in range(F):
                inds = field_idx[f]
                if len(inds) == 0:
                    continue
                # z_f: (bsz, nf), V_f: (nf, F, K, C) -> (bsz, F, K, C)
                field_vec[f] = np.einsum('bi,igkc->bgkc', z[:, inds], V[inds])

            for c in range(C):
                for f in range(F):
                    for g in range(f + 1, F):
                        scores[:, c] += np.sum(field_vec[f, g, :, c] * field_vec[g, f, :, c], axis=1)

            # Backward
            g = softmax_grad(scores, yy)  # (bsz, C)

            gw0 = g.sum(0)
            gw = z.T @ g

            gV = np.zeros_like(V)
            for f in range(F):
                inds = field_idx[f]
                if len(inds) == 0:
                    continue
                z_f = z[:, inds]  # (bsz, nf)
                # For each i in field f, gV[i, g, k, c] += z_i * field_vec[g, f, k, c]
                # field_vec[g, f] is (bsz, K, C)
                for gi, i in enumerate(inds):
                    zi = z_f[:, gi]  # (bsz,)
                    for g in range(F):
                        for c in range(C):
                            gV[i, g, :, c] += zi @ field_vec[g, f, :, c]  # (bsz,) @ (bsz, K) -> (K,)

            # L2
            gw0 += L2 * w0
            gw += L2 * w
            gV += L2 * V

            grads = [gw0, gw, gV]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Precompute inference tables
    # lin_table[F][256][C] = enc[f][v] @ w[field_idx[f], :]
    # fm_table[F][256][F][K][C] = enc[f][v] @ V[field_idx[f], :, :, :]
    lin_table = np.zeros((F, 256, C), np.float32)
    fm_table = np.zeros((F, 256, F, K, C), np.float32)
    for f in range(F):
        inds = field_idx[f]
        if len(inds) == 0:
            continue
        E = enc[f]  # (256, nf)
        lin_table[f] = (E @ w[inds]).astype(np.float32)
        for g in range(F):
            for k in range(K):
                for c in range(C):
                    fm_table[f, :, g, k, c] = (E @ V[inds, g, k, c]).astype(np.float32)

    # Write weights
    # Magic, F, K, C
    out = struct.pack("<4i", 0x46464D31, F, K, C)
    out += w0.astype("<f4").tobytes()
    out += lin_table.astype("<f4").tobytes()
    out += fm_table.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Field-aware Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: 14-byte records (one byte per field). Output: 1-byte class index.
 * Weights: magic 0x46464D31, F, K, C; w0[C], lin[F][256][C], fm[F][256][F][K][C]. */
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
    if (nw < 16 || hd[0] != 0x46464D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], K = hd[2], C = hd[3];
    if (F != 14 || K != 4 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }

    /* Expected size: 16 + 4*C + 4*F*256*C + 4*F*256*F*K*C */
    long expected = 16L
        + 4L * C
        + 4L * F * 256 * C
        + 4L * F * 256 * F * K * C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *w0 = p; p += C;
    const float *lin = p; p += (long)F * 256 * C;
    const float *fm = p;  /* F * 256 * F * K * C */

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)F) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, F); return 3; }

        float score[2] = {w0[0], w0[1]};
        float field_vec[14][14][4][2];  /* [f][g][k][c] */
        memset(field_vec, 0, sizeof(field_vec));

        for (int f = 0; f < F; f++) {
            unsigned char v = xi[f];
            const float *lin_f = lin + ((long)f * 256 + v) * C;
            score[0] += lin_f[0];
            score[1] += lin_f[1];

            const float *fm_f = fm + (((long)f * 256 + v) * F + 0) * K * C;
            for (int g = 0; g < F; g++) {
                for (int kk = 0; kk < K; kk++) {
                    field_vec[f][g][kk][0] += fm_f[(g * K + kk) * C + 0];
                    field_vec[f][g][kk][1] += fm_f[(g * K + kk) * C + 1];
                }
            }
        }

        for (int c = 0; c < C; c++) {
            for (int f = 0; f < F; f++) {
                for (int g = f + 1; g < F; g++) {
                    float sum = 0.0f;
                    for (int kk = 0; kk < K; kk++) {
                        sum += field_vec[f][g][kk][c] * field_vec[g][f][kk][c];
                    }
                    score[c] += sum;
                }
            }
        }

        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```