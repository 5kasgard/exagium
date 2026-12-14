```hypothesis
Family: label-poly2 (linear + ordinal pairwise interactions). Adult has 6 ordinal features; adding their 21 pairwise products (including squares) lets a linear model capture curvature and interactions (e.g., age×hours-per-week, capital-gain×capital-loss) that label-linear misses. Inference adds only ~6 subtractions, 6 divisions, 21 multiplies, and 42 multiply-adds (C=2), keeping cost near label-linear. If dev accuracy ≤ 0.8524, interactions don't help or overfit.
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
    types = card["input"]["types"]
    d = card["input"]["bytes"]
    rng = np.random.default_rng(SEED)

    enc = []
    ordinal_feature_indices = []
    ordinal_col_indices = []
    col = 0
    for j, t in enumerate(types):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu = v.mean()
            sd = v.std() or 1.0
            E = ((np.arange(256, dtype=np.float64) - mu) / sd)[:, None]
            enc.append(E)
            ordinal_feature_indices.append(j)
            ordinal_col_indices.append(col)
            col += 1
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), dtype=np.float64)
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
            col += len(vals)

    Z_orig = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    n, dim_orig = Z_orig.shape

    Z_ord = Z_orig[:, ordinal_col_indices]
    n_ord = Z_ord.shape[1]

    pairs = []
    for i in range(n_ord):
        for j in range(i, n_ord):
            pairs.append((i, j))
    num_pairs = len(pairs)
    Z_poly2 = np.empty((n, num_pairs), dtype=np.float32)
    for p, (i, j) in enumerate(pairs):
        Z_poly2[:, p] = Z_ord[:, i] * Z_ord[:, j]

    Z_full = np.concatenate([Z_orig, Z_poly2], axis=1)
    dim_full = dim_orig + num_pairs

    W = (rng.uniform(-1, 1, (dim_full, C)) * math.sqrt(6.0 / dim_full)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_full[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    T_list = []
    off = 0
    for E in enc:
        num_vals = E.shape[1]
        T_j = (E.astype(np.float32) @ W[off:off+num_vals]).astype(np.float32)
        T_list.append(T_j)
        off += num_vals

    W_poly2 = W[dim_orig:]

    mu_list = []
    sd_list = []
    for j in ordinal_feature_indices:
        v = X[:, j].astype(np.float64)
        mu = v.mean()
        sd = v.std() or 1.0
        mu_list.append(mu)
        sd_list.append(sd)

    out = bytearray()
    out += struct.pack("<5i", 0x504F4C32, d, 0, C, len(ordinal_feature_indices))
    out += struct.pack(f"<{len(ordinal_feature_indices)}i", *ordinal_feature_indices)
    out += np.array(mu_list, dtype=np.float32).tobytes()
    out += np.array(sd_list, dtype=np.float32).tobytes()
    for T_j in T_list:
        out += T_j.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    out += W_poly2.astype("<f4").tobytes()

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
    int32_t *hdr = (int32_t *)wb;
    if (nw < 20 || hdr[0] != 0x504F4C32) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hdr[1], H = hdr[2], C = hdr[3], num_ordinal = hdr[4];
    if (H != 0 || C < 1 || C > 256 || num_ordinal < 0 || num_ordinal > d) { fprintf(stderr, "bad weights header\n"); return 3; }
    int num_pairs = num_ordinal * (num_ordinal + 1) / 2;
    int32_t *ordinal_indices = (int32_t *)(hdr + 5);
    float *mu = (float *)(ordinal_indices + num_ordinal);
    float *sd = mu + num_ordinal;
    float *T = sd + num_ordinal;
    float *bias = T + (long)d * 256 * C;
    float *poly2_w = bias + C;
    long expected = (long)(5 + num_ordinal) * 4 + (long)num_ordinal * 4 * 2 + (long)d * 256 * C * 4 + (long)C * 4 + (long)num_pairs * C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *logits = malloc(sizeof(float) * C);
    float *z = malloc(sizeof(float) * num_ordinal);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) logits[c] = bias[c];
        for (int j = 0; j < d; j++) {
            const float *tj = T + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) logits[c] += tj[c];
        }
        for (int o = 0; o < num_ordinal; o++) {
            int idx = ordinal_indices[o];
            z[o] = (xi[idx] - mu[o]) / sd[o];
        }
        int p = 0;
        for (int i = 0; i < num_ordinal; i++) {
            for (int j = i; j < num_ordinal; j++) {
                float prod = z[i] * z[j];
                const float *pw = poly2_w + (long)p * C;
                for (int c = 0; c < C; c++) logits[c] += prod * pw[c];
                p++;
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```