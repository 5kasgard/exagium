```hypothesis
Factorization Machine (degree-2) with per-class latent factors (f=4) on the same quantized/one-hot encoding as label-linear.
Captures pairwise feature interactions with O(d·f) extra parameters, keeping inference fast (≈2–3× linear cost).
If dev accuracy ≤0.8524 or Ir/item >2000, the model does not justify its complexity.
```

```python
"""Factorization Machine (degree-2) for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Encoding: ordinal -> z-scored (256 bins), categorical -> one-hot over training values (255=unseen).
FM with per-class factors (f=4), Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Exports: magic 0x464D4C31, d, f, C; float32 T_lin[d][256][C], T_v[d][256][C*f], w0[C]."""
import json, math, struct, sys

import numpy as np

FM_DIM = 4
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
    types = card["input"]["types"]

    rng = np.random.default_rng(SEED)

    # Build encoders per feature
    enc = []
    dims = []
    for j, t in enumerate(types):
        if t == "ordinal":
            v = X[:, j].astype(np.float64)
            mu, sd = v.mean(), v.std() or 1.0
            E = ((np.arange(256) - mu) / sd).astype(np.float32)[:, None]
            enc.append(E)
            dims.append(1)
        else:
            vals = np.unique(X[:, j])
            n_vals = len(vals)
            E = np.zeros((256, n_vals), dtype=np.float32)
            E[vals, np.arange(n_vals)] = 1.0
            enc.append(E)
            dims.append(n_vals)

    # Concatenate encoded features
    k = sum(dims)
    n = X.shape[0]
    Z = np.empty((n, k), dtype=np.float32)
    off = 0
    for j in range(d):
        dim_j = dims[j]
        Z[:, off:off+dim_j] = enc[j][X[:, j]]
        off += dim_j

    # Initialize parameters
    W_lin = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    V = (rng.uniform(-1, 1, (k, C, FM_DIM)) * math.sqrt(6.0 / (k * FM_DIM))).astype(np.float32)
    w0 = np.zeros(C, dtype=np.float32)

    # Adam state
    m_W, v_W = np.zeros_like(W_lin), np.zeros_like(W_lin)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    m_w0, v_w0 = np.zeros_like(w0), np.zeros_like(w0)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Zb = Z[idx]
            yb = y[idx]
            b = len(yb)

            # Forward
            linear = Zb @ W_lin                      # (b, C)
            a = Zb @ V                               # (b, C, f)
            Z2b = Zb * Zb
            V2 = V * V
            b_term = Z2b @ V2                        # (b, C, f)
            interaction = 0.5 * np.sum(a*a - b_term, axis=2)  # (b, C)
            logits = w0 + linear + interaction

            # Softmax + cross-entropy gradient
            max_logits = np.max(logits, axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
            dlogits = probs
            dlogits[np.arange(b), yb] -= 1.0
            dlogits /= b

            # Gradients
            dw0 = np.sum(dlogits, axis=0)
            dW_lin = Zb.T @ dlogits + L2 * W_lin

            a_times_dlogits = a * dlogits[:, :, None]           # (b, C, f)
            term1 = np.einsum('bi,bcf->icf', Zb, a_times_dlogits)  # (k, C, f)
            term2 = Z2b.T @ dlogits                                # (k, C)
            dV = term1 - V * term2[:, :, None] + L2 * V

            # Adam updates
            t += 1
            for param, grad, m, v in ((W_lin, dW_lin, m_W, v_W),
                                      (V, dV, m_V, v_V),
                                      (w0, dw0, m_w0, v_w0)):
                m *= 0.9; m += 0.1 * grad
                v *= 0.999; v += 0.001 * grad * grad
                m_hat = m / (1 - 0.9**t)
                v_hat = v / (1 - 0.999**t)
                param -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Build lookup tables
    T_lin_list, T_v_list = [], []
    off = 0
    for j in range(d):
        dim_j = dims[j]
        E_j = enc[j]
        W_lin_j = W_lin[off:off+dim_j]
        V_j = V[off:off+dim_j]
        T_lin_list.append(E_j @ W_lin_j)                    # (256, C)
        T_v_list.append((E_j @ V_j).reshape(256, C * FM_DIM))  # (256, C*f)
        off += dim_j

    T_lin_all = np.stack(T_lin_list).astype("<f4")   # (d, 256, C)
    T_v_all = np.stack(T_v_list).astype("<f4")       # (d, 256, C*f)
    w0 = w0.astype("<f4")

    magic = 0x464D4C31  # 'FML1'
    header = struct.pack("<4i", magic, d, FM_DIM, C)
    out = header + T_lin_all.tobytes() + T_v_all.tobytes() + w0.tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine (degree-2) inference for label tasks.
 * ./infer weights.bin in.rec N
 * Each input record: d bytes (d=14). Output: 1 byte class index (argmax, first max wins). */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], f = hd[2], C = hd[3];
    if (C != 2 || f <= 0 || d <= 0) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * C + (long)d * 256 * C * f + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *T_lin = (const float *)(hd + 4);
    const float *T_v = T_lin + (long)d * 256 * C;
    const float *w0 = T_v + (long)d * 256 * C * f;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float acc[2], sum_v[2][8], sum_sq_v[2][8];  // f <= 8 in practice

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        acc[0] = w0[0]; acc[1] = w0[1];
        for (int c = 0; c < C; c++)
            for (int fi = 0; fi < f; fi++)
                sum_v[c][fi] = sum_sq_v[c][fi] = 0.0f;

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            long base = (long)j * 256 + v;
            // linear part
            acc[0] += T_lin[base * C + 0];
            acc[1] += T_lin[base * C + 1];
            // interaction factors
            for (int c = 0; c < C; c++) {
                long vbase = (base * C + c) * f;
                for (int fi = 0; fi < f; fi++) {
                    float val = T_v[vbase + fi];
                    sum_v[c][fi] += val;
                    sum_sq_v[c][fi] += val * val;
                }
            }
        }

        for (int c = 0; c < C; c++) {
            for (int fi = 0; fi < f; fi++) {
                float sv = sum_v[c][fi];
                float interaction = 0.5f * (sv * sv - sum_sq_v[c][fi]);
                acc[c] += interaction;
            }
        }

        unsigned char best = (acc[0] > acc[1]) ? 0 : 1;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```