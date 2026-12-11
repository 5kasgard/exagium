```hypothesis
Family: label-enslinear (bagged linear ensemble). Trains 3 logistic regression models on bootstrap samples, averages logits at inference. Expected to beat label-linear (0.9613) by reducing variance, reaching ~0.97 accuracy at ~3x cost (~15k Ir/item), cheaper than label-gbdt (41k). Failure: if bootstrap diversity is low or linear models are too biased for this task, accuracy stays near 0.96.
```
```python
"""Bagged linear ensemble for label tasks: trains K logistic regression models on bootstrap samples.
Exports as concatenated per-byte lookup tables: magic 0x454E5331, d, K, C; then K times (T[d][256][C], b1[C])."""
import json, math, struct, sys

import numpy as np

K = 3  # number of models in ensemble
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
    d = X.shape[1]
    n = X.shape[0]

    # Compute encoding on full training set (shared across models)
    enc = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals))); E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)

    enc_dims = [E.shape[1] for E in enc]
    total_enc_dim = sum(enc_dims)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    all_models = []  # list of (W1, b1) for each model

    for k in range(K):
        rng = np.random.default_rng(SEED + k)
        # Bootstrap sample
        idx = rng.choice(n, size=n, replace=True)
        Xb = X[idx]
        yb = y[idx]

        # Build Z for bootstrap sample
        Zb = np.concatenate([E[Xb[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)

        # Initialize weights
        W1 = (rng.uniform(-1, 1, (total_enc_dim, C)) * math.sqrt(6.0 / total_enc_dim)).astype(np.float32)
        b1 = np.zeros(C, np.float32)
        params = [W1, b1]
        state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

        t = 0
        for _ in range(epochs):
            order = rng.permutation(n)
            for s in range(0, n, BATCH):
                bidx = order[s:s + BATCH]
                z, yy = Zb[bidx], yb[bidx]

                # Softmax gradient
                S = z @ W1 + b1
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                g = (P / len(yy)).astype(np.float32)

                grads = [z.T @ g + L2 * W1, g.sum(0)]

                t += 1
                for i, (p, gr) in enumerate(zip(params, grads)):
                    m, v = state[i]
                    m *= 0.9; m += 0.1 * gr
                    v *= 0.999; v += 0.001 * gr * gr
                    p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

        all_models.append((W1, b1))

    # Build per-model lookup tables T_k
    model_tables = []  # list of (T_k, b1_k)
    for W1, b1 in all_models:
        T_k = []
        off = 0
        for j, E in enumerate(enc):
            T_j = (E.astype(np.float32) @ W1[off:off + E.shape[1]]).astype(np.float32)  # (256, C)
            T_k.append(T_j)
            off += E.shape[1]
        T_k = np.stack(T_k, axis=0)  # (d, 256, C)
        model_tables.append((T_k, b1.astype(np.float32)))

    # Write weights file
    out = struct.pack("<4i", 0x454E5331, d, K, C)
    for T_k, b1_k in model_tables:
        out += T_k.astype("<f4").tobytes()
        out += b1_k.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Bagged linear ensemble for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins).
 * Format: magic 0x454E5331, d, K, C; then K times (T[d][256][C] float32, b1[C] float32). */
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
    if (nw < 16 || hd[0] != 0x454E5331) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || K < 1 || K > 10) { fprintf(stderr, "bad header values\n"); return 3; }
    long expected = 16 + (long)K * ((long)d * 256 * C + C) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *model_data = (const float *)(hd + 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) scores[c] = 0.0f;

        const float *model_ptr = model_data;
        for (int m = 0; m < K; m++) {
            const float *T = model_ptr;
            const float *b1 = T + (long)d * 256 * C;

            for (int c = 0; c < C; c++) scores[c] += b1[c];

            for (int j = 0; j < d; j++) {
                const float *t = T + ((long)j * 256 + xi[j]) * C;
                for (int c = 0; c < C; c++) scores[c] += t[c];
            }

            model_ptr = b1 + C;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(scores);
    if (x) free(x);
    free(hd);
    return 0;
}
```