```hypothesis
Family: label-quad. Adds squared terms for the 6 ordinal features (age, fnlwgt, education-num, capital-gain, capital-loss, hours-per-week) to the linear model, capturing non-monotonic relationships (e.g., income peaks at mid-career). Cost increase ~40% (extra 256*2*C floats per ordinal feature). If dev accuracy ≤ 0.853 (≈linear + noise), the quadratic terms do not justify the cost.
```
```python
import json, math, struct, sys

import numpy as np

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
    d = card["input"]["bytes"]
    types = card["input"]["types"]

    ordinal_idx = [j for j, t in enumerate(types) if t == "ordinal"]
    n_ord = len(ordinal_idx)

    rng = np.random.default_rng(SEED)

    # Build expanded design matrix Z and store inference parameters per original feature
    Z_list = []
    inf_params = []  # per original feature: tuple for later table construction

    for j, t in enumerate(types):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            z = (v - mu) / sd
            z2 = z * z
            Z_list.append(z.astype(np.float32))
            Z_list.append(z2.astype(np.float32))
            inf_params.append(("ordinal", mu, sd))
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), dtype=np.float32)
            E[vals, np.arange(len(vals))] = 1.0
            Z_list.append(E[X[:, j]].astype(np.float32))
            inf_params.append(("categorical", vals, E))

    Z = np.concatenate(Z_list, axis=1)
    n, k = Z.shape

    # Linear model (logistic regression) with Adam
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)

            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Precompute per-original-feature contribution tables for inference
    col_idx = 0
    T_all = []

    for j in range(d):
        typ = inf_params[j][0]
        if typ == "ordinal":
            mu, sd = inf_params[j][1], inf_params[j][2]
            W_lin = W[col_idx]
            W_quad = W[col_idx + 1]
            col_idx += 2

            vals = np.arange(256, dtype=np.float32)
            z = (vals - mu) / sd
            z2 = z * z
            T = np.zeros((256, 2, C), dtype=np.float32)
            for c in range(C):
                T[:, 0, c] = z * W_lin[c]
                T[:, 1, c] = z2 * W_quad[c]
            T_all.append(T)
        else:
            vals_unique, E = inf_params[j][1], inf_params[j][2]
            W_cat = W[col_idx:col_idx + len(vals_unique)]
            col_idx += len(vals_unique)
            T = E @ W_cat  # (256, C)
            T_all.append(T)

    assert col_idx == k

    # Write weights file: magic, d, C, n_ord, ordinal_mask[14], then tables, then bias
    ordinal_mask = bytes([1 if t == "ordinal" else 0 for t in types])
    out = struct.pack("<4i", 0x51554144, d, C, n_ord)  # "QUAD"
    out += ordinal_mask
    for j in range(d):
        out += T_all[j].astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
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
    if (nw < 16 + 14 || hd[0] != 0x51554144) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], n_ord = hd[3];
    if (d != 14 || C != 2 || n_ord != 6) { fprintf(stderr, "unexpected dims\n"); return 3; }

    unsigned char *ordinal_mask = wb + 16;
    const float *T = (const float *)(wb + 16 + d);

    long expected_floats = 0;
    for (int j = 0; j < d; j++) {
        expected_floats += ordinal_mask[j] ? 256 * 2 * C : 256 * C;
    }
    expected_floats += C;
    long expected_bytes = 16 + d + expected_floats * 4;
    if (nw != expected_bytes) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected_bytes); return 3; }

    const float *bias = T + expected_floats - C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float scores[2] = {bias[0], bias[1]};
        const float *T_ptr = T;
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            if (ordinal_mask[j]) {
                const float *tv = T_ptr + v * 2 * C;
                for (int c = 0; c < C; c++) {
                    scores[c] += tv[c] + tv[C + c];
                }
                T_ptr += 256 * 2 * C;
            } else {
                const float *tv = T_ptr + v * C;
                for (int c = 0; c < C; c++) {
                    scores[c] += tv[c];
                }
                T_ptr += 256 * C;
            }
        }

        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```