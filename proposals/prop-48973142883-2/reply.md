```hypothesis
Family: label-fm (factorization machine, degree 2, latent dim k=4).  
Why: Adult has strong pairwise interactions (e.g., education×occupation, marital×sex) that linear models miss. A factorization machine captures all pairwise interactions with O(d·k) parameters and inference cost, where d≈100–200 (encoded features) and k=4 keeps it tiny. The per-byte lookup tables (linear + embedding per column/value) make inference ~2× label-linear cost but should gain 0.5–1% accuracy.  
Failure signal: dev accuracy ≤ label-linear (0.8524) or Ir/item > 1500.
```

```python
"""label-fm: Factorization Machine (degree 2) for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Encoding: ordinal -> z-scored (1 dim), categorical -> one-hot over training values.
FM: score_c = b_c + sum_i w_{c,i} x_i + 0.5 sum_f ( (sum_i V_{c,i,f} x_i)^2 - sum_i V_{c,i,f}^2 x_i^2 )
Trained with Adam (lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n))).
Exported as per-byte lookup tables: magic 0x464D3231, d_cols, k, C; float32 b[C], lin[C][d_cols][256], emb[C][d_cols][256][k]."""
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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d_cols = card["input"]["bytes"]
    types = card["input"]["types"]
    rng = np.random.default_rng(SEED)

    # Build per-column encoders E_j: (256, d_j)
    encoders = []
    offsets = []
    off = 0
    for j, t in enumerate(types):
        col = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = col.mean(), col.std() or 1.0
            E = ((np.arange(256) - mu) / sd)[:, None]  # (256,1)
            encoders.append(E)
            offsets.append(off)
            off += 1
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), dtype=np.float64)
            E[vals, np.arange(len(vals))] = 1.0
            encoders.append(E)
            offsets.append(off)
            off += len(vals)
    d = off  # total encoded dimension

    # Precompute encoded feature matrix Z (n, d)
    Z_list = []
    for j in range(d_cols):
        Z_list.append(encoders[j][X[:, j]])
    Z = np.concatenate(Z_list, axis=1).astype(np.float32)
    n = Z.shape[0]

    # Initialize FM parameters per class
    # w_c: (d,), V_c: (d, K), b_c: scalar
    params = []
    for _ in range(C):
        w = (rng.uniform(-1, 1, d) * math.sqrt(6.0 / d)).astype(np.float32)
        V = (rng.uniform(-1, 1, (d, K)) * math.sqrt(6.0 / (d + K))).astype(np.float32)
        b = np.array(0.0, dtype=np.float32)
        params.append([w, V, b])

    # Adam state
    state = []
    for p_list in params:
        s = []
        for p in p_list:
            s.append((np.zeros_like(p), np.zeros_like(p)))
        state.append(s)

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z = Z[idx]          # (B, d)
            yy = y[idx]         # (B,)
            B = z.shape[0]

            # Forward pass: compute scores for each class
            scores = np.zeros((B, C), dtype=np.float32)
            # We'll also store intermediates for backward
            a = []  # list of (B, K) per class: V^T z
            for c in range(C):
                w, V, b = params[c]
                lin = z @ w + b
                zV = z @ V          # (B, K)
                a.append(zV)
                # interaction term
                inter = 0.5 * np.sum(zV * zV - (z * z) @ (V * V), axis=1)
                scores[:, c] = lin + inter

            # Softmax + cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grads_out = probs / B   # (B, C)

            # Backward pass per class
            grads = []
            for c in range(C):
                g = grads_out[:, c]  # (B,)
                w, V, b = params[c]
                zV = a[c]
                # dL/db = sum g
                g_b = g.sum()
                # dL/dw = z^T g
                g_w = z.T @ g + L2 * w
                # dL/dV = z^T (g * zV) - (z^2)^T (g * V)  ??? Let's derive:
                # interaction = 0.5 sum_f ( (V_f^T z)^2 - (V_f^2)^T (z^2) )
                # d/dV_{i,f} = g * ( zV_f * z_i - V_{i,f} * z_i^2 )
                # So for each f: g * zV_f is (B,) vector, multiply by z (B,d) -> (B,d) then sum over B.
                # and g * V_f is (B,) * (d,) -> broadcast? Actually V_f is (d,), so g[:,None] * V_f[None,:] gives (B,d)
                # then multiply by z^2 (B,d) and sum over B.
                # We can compute efficiently:
                g_V = np.zeros_like(V)
                for f in range(K):
                    gzV = g * zV[:, f]          # (B,)
                    g_V[:, f] = z.T @ gzV - (z * z).T @ (g * V[:, f])
                g_V += L2 * V
                grads.append([g_w, g_V, np.array(g_b, dtype=np.float32)])

            # Adam update
            t += 1
            for c in range(C):
                for i, (p, gr) in enumerate(zip(params[c], grads[c])):
                    m, v = state[c][i]
                    m *= 0.9; m += 0.1 * gr
                    v *= 0.999; v += 0.001 * gr * gr
                    m_hat = m / (1 - 0.9 ** t)
                    v_hat = v / (1 - 0.999 ** t)
                    p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export per-byte lookup tables
    # For each class c, column j, value v:
    #   lin[c][j][v] = E_j[v] @ w_c
    #   emb[c][j][v][f] = E_j[v] @ V_c[:, f]
    lin_tables = np.zeros((C, d_cols, 256), dtype=np.float32)
    emb_tables = np.zeros((C, d_cols, 256, K), dtype=np.float32)
    for c in range(C):
        w, V, _ = params[c]
        for j in range(d_cols):
            E = encoders[j]  # (256, d_j)
            start = offsets[j]
            end = start + E.shape[1]
            w_slice = w[start:end]
            V_slice = V[start:end, :]
            lin_tables[c, j] = E @ w_slice
            emb_tables[c, j] = E @ V_slice

    # Pack weights.bin
    # magic, d_cols, K, C
    out = struct.pack("<4i", 0x464D3231, d_cols, K, C)
    # biases
    biases = np.array([params[c][2] for c in range(C)], dtype=np.float32)
    out += biases.tobytes()
    # lin tables: C * d_cols * 256 floats
    out += lin_tables.astype("<f4").tobytes()
    # emb tables: C * d_cols * 256 * K floats
    out += emb_tables.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-fm inference: ./infer weights.bin in.rec N
 * Input record: d_cols bytes (one per original column).
 * Output record: 1 byte (class index 0..C-1).
 * Weights format: magic(0x464D3231), d_cols, K, C (int32); then float32:
 *   b[C], lin[C][d_cols][256], emb[C][d_cols][256][K] */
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x464D3231) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d_cols = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d_cols < 1 || d_cols > 256 || K < 1 || K > 256) {
        fprintf(stderr, "bad weights dims\n"); return 3;
    }
    const float *p = (const float *)(hd + 4);
    const float *bias = p; p += C;
    const float *lin = p;  p += (long)C * d_cols * 256;
    const float *emb = p;  p += (long)C * d_cols * 256 * K;
    long expected = 16 + 4L * (C + (long)C * d_cols * 256 + (long)C * d_cols * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *score = malloc(sizeof(float) * C);
    float *sum_vx = malloc(sizeof(float) * K);
    float *sum_v2x2 = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d_cols) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d_cols); return 3; }

        for (int c = 0; c < C; c++) {
            score[c] = bias[c];
            for (int f = 0; f < K; f++) { sum_vx[f] = 0.0f; sum_v2x2[f] = 0.0f; }
            for (int j = 0; j < d_cols; j++) {
                unsigned char v = xi[j];
                score[c] += lin[((long)c * d_cols + j) * 256 + v];
                const float *e = emb + ((long)c * d_cols + j) * 256 * K + v * K;
                for (int f = 0; f < K; f++) {
                    float val = e[f];
                    sum_vx[f] += val;
                    sum_v2x2[f] += val * val;
                }
            }
            float inter = 0.0f;
            for (int f = 0; f < K; f++) inter += 0.5f * (sum_vx[f] * sum_vx[f] - sum_v2x2[f]);
            score[c] += inter;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```