```hypothesis
Family: label-fm — a second-order factorization machine over the card's per-byte fields (each of the 14 bytes, binned or categorical, is one field with a 256-way vocabulary; field f, value v contributes a linear term L[f][v] and an E-dim embedding V[f][v]; the interaction term uses the identity sum_{f<f'} <v_f,v_f'> = (||S||^2 - Q)/2, S = sum of chosen embeddings, Q = sum of their squared norms).
Why: Adult's signal is largely low-order feature conjunctions (education x hours, occupation x age); a full pairwise FM captures exactly that with far fewer parameters than a 3584-way one-hot MLP, trains fast and deterministically in numpy, and infers with ~14*E gathers plus a small dot — well under label-gbdt's 7570 Ir/item and likely under the recorded fm point's 4367.
Evidence it fails: dev accuracy at or below label-gbdt's 0.8664 (±0.0042), or no accuracy/cost point on the front beyond the existing 0.8680/4367 fm entry.
```

```python
"""label-fm: second-order factorization machine over per-byte fields.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Each byte is a field with 256 possible values. Score = w0 + sum_f L[f, x_f]
    + 0.5 * (||sum_f V[f, x_f]||^2 - sum_f ||V[f, x_f]||^2).
Trained with Adam on logistic loss, float32, fixed seed. Exported as int32 magic 0x314D4F46,
d, E, C; float32 L[d*256], V[d*256*E], w0."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import json, math, struct, sys

import numpy as np

SEED, E, LR, BATCH, SAMPLES, MAX_EPOCHS = 1, 16, 0.05, 256, 900000, 60


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.int64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float32)
    n = len(y)
    rng = np.random.default_rng(SEED)
    L = np.zeros((d, 256), np.float32)
    V = rng.normal(0.0, 0.05, (d, 256, E)).astype(np.float32)
    w0 = np.float32(0.0)
    # Adam state
    mL, vL = np.zeros_like(L), np.zeros_like(L)
    mV, vV = np.zeros_like(V), np.zeros_like(V)
    mw0, vw0 = np.float32(0.0), np.float32(0.0)
    b1, b2, eps = 0.9, 0.999, 1e-8
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            emb = np.stack([V[j][xb[:, j]] for j in range(d)], axis=0)      # (d, b, E)
            S = emb.sum(axis=0)                                             # (b, E)
            Q = (emb * emb).sum(axis=(0, 2))                                # (b,)
            lin = L[np.arange(d)[None, :], xb].sum(axis=1) + w0             # (b,)
            z = lin + 0.5 * ((S * S).sum(axis=1) - Q)
            p = 1.0 / (1.0 + np.exp(-z.astype(np.float64)))
            g = ((p - yb) / len(idx)).astype(np.float32)                    # (b,)
            # linear grads: accumulate per field
            gL = np.zeros_like(L)
            for j in range(d):
                np.add.at(gL[j], xb[:, j], g)
            gV = g[:, None] * (S[None, :, :] - emb)                         # (d, b, E)
            t += 1
            c1 = 1 - b1 ** t
            c2 = 1 - b2 ** t
            mw0 = b1 * mw0 + (1 - b1) * g.sum()
            vw0 = b2 * vw0 + (1 - b2) * (g.sum() ** 2)
            w0 -= LR * (mw0 / c1) / (math.sqrt(vw0 / c2) + eps)
            mL = b1 * mL + (1 - b1) * gL
            vL = b2 * vL + (1 - b2) * gL * gL
            L -= LR * (mL / c1) / (np.sqrt(vL / c2) + eps)
            gVsum = gV.sum(axis=1)                                          # (d, E)
            mV = b1 * mV + (1 - b1) * gVsum
            vV = b2 * vV + (1 - b2) * gVsum * gVsum
            V -= LR * (mV / c1) / (np.sqrt(vV / c2) + eps)[None, None, :]
    out = struct.pack("<4i", 0x314D4F46, d, E, int(card["classes"]))
    out += L.astype("<f4").tobytes() + V.astype("<f4").tobytes() + struct.pack("<f", float(w0))
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-fm: second-order factorization machine over per-byte fields.
 * ./infer weights.bin in.rec N  — reads N records of d bytes, writes N 1-byte class records.
 * Weights: int32 magic 0x314D4F46, d, E, C; float32 L[d*256], V[d*256*E], w0.
 * score = w0 + sum_f L[f*256+x_f] + 0.5*(||S||^2 - Q), S = sum of chosen embeddings, Q = sum of squared norms. */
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
    if (nw < 16 || hd[0] != 0x314D4F46) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], C = hd[3];
    if (d < 1 || d > 4096 || E < 1 || E > 1024 || C != 2 ||
        nw != 16 + 4L * ((long)d * 256 + (long)d * 256 * E + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *L = (const float *)(hd + 4);
    const float *V = L + (long)d * 256;
    float w0; memcpy(&w0, V + (long)d * 256 * E, sizeof(float));
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *S = malloc(sizeof(float) * E);
    unsigned char cls[2] = {0, 1};
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int e = 0; e < E; e++) S[e] = 0.0f;
        float z = w0, Q = 0.0f;
        for (int j = 0; j < d; j++) {
            z += L[(long)j * 256 + xi[j]];
            const float *v = V + ((long)j * 256 + xi[j]) * E;
            for (int e = 0; e < E; e++) { S[e] += v[e]; Q += v[e] * v[e]; }
        }
        float inter = 0.0f;
        for (int e = 0; e < E; e++) inter += S[e] * S[e];
        z += 0.5f * (inter - Q);
        unsigned char best = z > 0.0f ? 1 : 0;
        (void)C;
        put_rec(stdout, &cls[best], 1);
    }
    return 0;
}
```