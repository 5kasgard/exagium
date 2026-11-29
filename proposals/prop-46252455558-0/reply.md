```hypothesis
Family: label-fm (Factorization Machine with shared latent vectors and class-specific interaction weights).
Why: Adult has mixed ordinal/categorical features; FM captures pairwise interactions efficiently with O(d*k) parameters (k=8) and adds minimal inference overhead vs linear. The linear model ignores interactions; GBDT/MLP are heavier. FM should beat linear (0.8524) and approach MLP (0.8591) at near-linear cost.
Failure signal: dev accuracy ≤ 0.853 or inference cost > 2× label-linear.
```

```python
"""Factorization Machine for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Encoding: same as label-linear (ordinal z-scored, categorical one-hot).
Model: logits_c = linear_c + sum_f 0.5*( (sum_j v_jf)^2 - sum_j v_jf^2 ) * W_int_fc
where v_jf = E_j[x_j] @ V[:,f].  Exported as lookup tables per feature value.
Hyperparameters fixed: k=8, lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Deterministic seed=1."""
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

    # Build encoding matrices per feature
    enc = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])  # (256,1)
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)))
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)

    # Total expanded dimension D
    D = sum(E.shape[1] for E in enc)
    # Initialize parameters
    W_lin = (rng.uniform(-1, 1, (D, C)) * math.sqrt(6.0 / D)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)
    V = (rng.uniform(-1, 1, (D, K)) * math.sqrt(6.0 / D)).astype(np.float32)
    W_int = (rng.uniform(-1, 1, (K, C)) * math.sqrt(6.0 / K)).astype(np.float32)

    params = [W_lin, b_lin, V, W_int]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Build full design matrix Z (n, D)
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    n, _ = Z.shape

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]

            # Forward
            lin = z @ W_lin + b_lin  # (B, C)
            zv = z @ V               # (B, K)
            zv_sq = zv * zv
            z_sq = z * z
            V_sq = V * V
            zv_sq_sum = z_sq @ V_sq  # (B, K)
            inter = 0.5 * (zv * zv - zv_sq_sum)  # (B, K)
            logits = lin + inter @ W_int         # (B, C)

            # Backward
            g = softmax_grad(logits, yy)         # (B, C)
            # Gradients for W_int and inter
            grad_W_int = inter.T @ g + L2 * W_int  # (K, C)
            grad_inter = g @ W_int.T               # (B, K)
            # Gradient through inter = 0.5*(zv^2 - sum z_j^2 v_j^2)
            # d(inter)/d(zv) = zv
            # d(inter)/d(z) = for each feature j: z_j * v_j^2? Actually derivative of -0.5 * sum_j z_j^2 v_j^2 w.r.t z is -z_j * v_j^2.
            # But we have zv = z @ V, so we need to backprop through that.
            # Let's compute grad_zv = grad_inter * zv  (B, K)
            grad_zv = grad_inter * zv
            # Gradient w.r.t V: z.T @ grad_zv + L2*V
            grad_V = z.T @ grad_zv + L2 * V
            # Gradient w.r.t z from interaction part: grad_zv @ V.T - (z * (grad_inter @ V_sq.T))? Wait.
            # inter_f = 0.5*( (sum_j z_j v_jf)^2 - sum_j z_j^2 v_jf^2 )
            # d(inter_f)/d z_i = (sum_j z_j v_jf) * v_if - z_i * v_if^2
            # = zv_f * v_if - z_i * v_if^2
            # So grad_z_inter = grad_inter * zv @ V.T - (grad_inter @ V_sq.T) * z
            grad_z_inter = grad_zv @ V.T - (grad_inter @ V_sq.T) * z

            # Linear part gradients
            grad_W_lin = z.T @ g + L2 * W_lin
            grad_b_lin = g.sum(0)
            grad_z_lin = g @ W_lin.T

            grad_z = grad_z_lin + grad_z_inter

            grads = [grad_W_lin, grad_b_lin, grad_V, grad_W_int]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Prepare lookup tables for inference: for each feature j (0..d-1) and value v (0..255)
    # linear_table[j][v] = E_j[v] @ W_lin  (C)
    # latent_table[j][v] = E_j[v] @ V      (K)
    d = X.shape[1]
    linear_table = np.zeros((d, 256, C), dtype=np.float32)
    latent_table = np.zeros((d, 256, K), dtype=np.float32)
    off = 0
    for j, E in enumerate(enc):
        w = E.shape[1]
        linear_table[j] = (E @ W_lin[off:off + w]).astype(np.float32)
        latent_table[j] = (E @ V[off:off + w]).astype(np.float32)
        off += w

    # Pack weights: magic, d, K, C, then linear_table (d*256*C), latent_table (d*256*K), W_int (K*C), b_lin (C)
    magic = 0x464D4C31  # 'FML1'
    out = struct.pack("<4i", magic, d, K, C)
    out += linear_table.astype("<f4").tobytes()
    out += latent_table.astype("<f4").tobytes()
    out += W_int.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (d from header). Output: one byte class index (argmax). */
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
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || K < 1) { fprintf(stderr, "bad header\n"); return 3; }

    size_t lin_sz = (size_t)d * 256 * C;
    size_t lat_sz = (size_t)d * 256 * K;
    size_t wint_sz = (size_t)K * C;
    size_t blin_sz = C;
    long expected = 16 + 4L * (lin_sz + lat_sz + wint_sz + blin_sz);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *lin = (const float *)(hd + 4);
    const float *lat = lin + lin_sz;
    const float *wint = lat + lat_sz;
    const float *blin = wint + wint_sz;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc_lin = malloc(sizeof(float) * C);
    float *acc_lat = malloc(sizeof(float) * K);
    float *acc_lat_sq = malloc(sizeof(float) * K);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) acc_lin[c] = blin[c];
        for (int f = 0; f < K; f++) { acc_lat[f] = 0.0f; acc_lat_sq[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            size_t base = ((size_t)j * 256 + xi[j]);
            const float *lin_ptr = lin + base * C;
            const float *lat_ptr = lat + base * K;
            for (int c = 0; c < C; c++) acc_lin[c] += lin_ptr[c];
            for (int f = 0; f < K; f++) {
                float v = lat_ptr[f];
                acc_lat[f] += v;
                acc_lat_sq[f] += v * v;
            }
        }

        for (int c = 0; c < C; c++) logits[c] = acc_lin[c];
        for (int f = 0; f < K; f++) {
            float inter = 0.5f * (acc_lat[f] * acc_lat[f] - acc_lat_sq[f]);
            const float *w = wint + f * C;
            for (int c = 0; c < C; c++) logits[c] += inter * w[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(acc_lin); free(acc_lat); free(acc_lat_sq); free(logits);
    return 0;
}
```