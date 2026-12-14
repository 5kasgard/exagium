```hypothesis
Factorization Machine (FM) with rank-8 pairwise interactions captures feature combinations
critical for Adult (e.g., education×occupation, marital-status×sex) that linear models miss.
Precomputed per-byte lookup tables keep inference fast: ~3 ops/feature/rank. Expects >0.855
dev accuracy at <1500 Ir/item. Fails if accuracy ≤0.8524 or cost ≥1500 Ir/item.
```
```python
"""Factorization Machine family for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy. Exports per-byte lookup tables
for linear + FM interaction terms (rank 8). Format: magic 0x464D4C31, d, r, C;
float32 w0[C], lin[d][256][C], v[d][256][r][C], vsq[d][256][r][C]."""
import json, math, struct, sys

import numpy as np

RANK = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.01, 1e-4, 64, 600000, 100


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
    types = card["input"]["types"]
    rng = np.random.default_rng(SEED)

    # Build expanded feature matrix Z (n x k) and mapping info
    n = X.shape[0]
    ord_idx = [j for j, t in enumerate(types) if t == "ordinal"]
    cat_idx = [j for j, t in enumerate(types) if t == "categorical"]
    # For each original feature, store: (start_expanded, length, is_ordinal, params)
    feat_info = []
    k = 0
    for j in range(d):
        if types[j] == "ordinal":
            v = X[:, j].astype(np.float64)
            mu, sd = v.mean(), v.std() or 1.0
            feat_info.append((k, 1, True, (mu, sd)))
            k += 1
        else:
            vals = np.unique(X[:, j])
            ncat = len(vals)
            feat_info.append((k, ncat, False, vals))
            k += ncat

    Z = np.zeros((n, k), dtype=np.float32)
    for j in range(d):
        start, length, is_ord, params = feat_info[j]
        if is_ord:
            mu, sd = params
            Z[:, start] = (X[:, j].astype(np.float32) - mu) / sd
        else:
            vals = params
            # map byte value to category index
            cat_map = np.full(256, -1, dtype=np.int32)
            cat_map[vals] = np.arange(len(vals))
            idx = cat_map[X[:, j]]
            valid = idx >= 0
            Z[valid, start + idx[valid]] = 1.0

    # FM parameters
    w0 = np.zeros(C, np.float32)
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    V = (rng.uniform(-1, 1, (k, RANK, C)) * math.sqrt(6.0 / (k * RANK))).astype(np.float32)
    params = [w0, W, V]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    n_batches = math.ceil(SAMPLES / n)
    for _ in range(min(MAX_EPOCHS, n_batches)):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z = Z[idx]          # (b, k)
            yy = y[idx]         # (b,)

            # Forward
            scores = w0 + z @ W                          # (b, C)
            for f in range(RANK):
                Vf = V[:, f, :]                          # (k, C)
                S = z @ Vf                               # (b, C)
                Q = (z * z) @ (Vf * Vf)                  # (b, C)
                scores += 0.5 * (S * S - Q)

            # Softmax + gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            P = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            dscores = (P / len(yy)).astype(np.float32)   # (b, C)

            # Gradients
            dw0 = dscores.sum(axis=0)
            dW = z.T @ dscores + L2 * W
            dV = np.zeros_like(V)
            for f in range(RANK):
                Vf = V[:, f, :]
                S = z @ Vf
                dV[:, f, :] = z.T @ (dscores * S) - (z * z).T @ (dscores * Vf) + L2 * Vf

            grads = [dw0, dW, dV]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Build lookup tables for inference
    # lin[j][v][c], v_table[j][v][f][c], vsq_table[j][v][f][c]
    lin = np.zeros((d, 256, C), dtype=np.float32)
    v_table = np.zeros((d, 256, RANK, C), dtype=np.float32)
    vsq_table = np.zeros((d, 256, RANK, C), dtype=np.float32)

    for j in range(d):
        start, length, is_ord, params = feat_info[j]
        if is_ord:
            mu, sd = params
            for v in range(256):
                z = (v - mu) / sd
                for c in range(C):
                    lin[j, v, c] = W[start, c] * z
                    for f in range(RANK):
                        vf = V[start, f, c]
                        v_table[j, v, f, c] = vf * z
                        vsq_table[j, v, f, c] = vf * vf * z * z
        else:
            vals = params
            cat_map = np.full(256, -1, dtype=np.int32)
            cat_map[vals] = np.arange(len(vals))
            for v in range(256):
                idx = cat_map[v]
                if idx >= 0:
                    e = start + idx
                    for c in range(C):
                        lin[j, v, c] = W[e, c]
                        for f in range(RANK):
                            vf = V[e, f, c]
                            v_table[j, v, f, c] = vf
                            vsq_table[j, v, f, c] = vf * vf
                # else: leave as zeros (unseen category)

    # Pack weights
    # Magic, d, RANK, C
    out = struct.pack("<4i", 0x464D4C31, d, RANK, C)
    out += w0.astype("<f4").tobytes()
    out += lin.astype("<f4").tobytes()
    out += v_table.astype("<f4").tobytes()
    out += vsq_table.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes. Output: 1 byte class index (argmax, first max wins).
 * Weight format: magic 0x464D4C31, int32 d, r, C; float32 w0[C], lin[d][256][C],
 * v[d][256][r][C], vsq[d][256][r][C]. */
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
    int d = hd[1], r = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d < 1 || r < 1) { fprintf(stderr, "bad header\n"); return 3; }

    size_t expected = 16
        + (size_t)C * 4
        + (size_t)d * 256 * C * 4
        + (size_t)d * 256 * r * C * 4
        + (size_t)d * 256 * r * C * 4;
    if ((size_t)nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *w0 = p; p += C;
    const float *lin = p; p += (size_t)d * 256 * C;
    const float *v = p; p += (size_t)d * 256 * r * C;
    const float *vsq = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *score = malloc(sizeof(float) * C);
    float *vsum = malloc(sizeof(float) * r * C);
    float *vsqsum = malloc(sizeof(float) * r * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) {
            score[c] = w0[c];
        }
        for (int f = 0; f < r; f++) {
            for (int c = 0; c < C; c++) {
                vsum[f * C + c] = 0.0f;
                vsqsum[f * C + c] = 0.0f;
            }
        }

        for (int j = 0; j < d; j++) {
            unsigned char vbyte = xi[j];
            const float *lin_j = lin + ((size_t)j * 256 + vbyte) * C;
            const float *v_j = v + ((size_t)j * 256 + vbyte) * r * C;
            const float *vsq_j = vsq + ((size_t)j * 256 + vbyte) * r * C;

            for (int c = 0; c < C; c++) score[c] += lin_j[c];
            for (int f = 0; f < r; f++) {
                for (int c = 0; c < C; c++) {
                    vsum[f * C + c] += v_j[f * C + c];
                    vsqsum[f * C + c] += vsq_j[f * C + c];
                }
            }
        }

        for (int c = 0; c < C; c++) {
            float inter = 0.0f;
            for (int f = 0; f < r; f++) {
                float s = vsum[f * C + c];
                inter += 0.5f * (s * s - vsqsum[f * C + c]);
            }
            score[c] += inter;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(score); free(vsum); free(vsqsum);
    return 0;
}
```