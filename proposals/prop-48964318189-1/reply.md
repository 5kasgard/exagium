```hypothesis
A GRU-based sequence model with byte embeddings can capture sequential dependencies in the 16-byte context more effectively than n-gram smoothing. The recurrent structure allows variable-order history weighting without the data sparsity of high-order n-grams. If dev accuracy does not exceed 0.5157 (label‑kn) with comparable or lower CPU cost, the family does not justify its complexity.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split, then fixed)
E = 32          # embedding dimension
H = 128         # GRU hidden size
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 20
CLIP = 1.0      # gradient clipping

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def gru_forward(x_emb, h0, params):
    """x_emb: (T, B, E), h0: (B, H) -> returns (h_T, cache)"""
    Wz, Wr, Wh, Uz, Ur, Uh, bz, br, bh = params
    T, B, E = x_emb.shape
    h = h0.copy()
    cache = []
    for t in range(T):
        x = x_emb[t]                     # (B, E)
        z = sigmoid(x @ Wz + h @ Uz + bz)
        r = sigmoid(x @ Wr + h @ Ur + br)
        h_tilde = np.tanh(x @ Wh + (r * h) @ Uh + bh)
        h_new = (1 - z) * h_tilde + z * h
        cache.append((x, h, z, r, h_tilde))
        h = h_new
    return h, cache

def gru_backward(dh_next, cache, params):
    Wz, Wr, Wh, Uz, Ur, Uh, bz, br, bh = params
    T = len(cache)
    dWz = np.zeros_like(Wz); dWr = np.zeros_like(Wr); dWh = np.zeros_like(Wh)
    dUz = np.zeros_like(Uz); dUr = np.zeros_like(Ur); dUh = np.zeros_like(Uh)
    dbz = np.zeros_like(bz); dbr = np.zeros_like(br); dbh = np.zeros_like(bh)
    dh = dh_next
    for t in reversed(range(T)):
        x, h_prev, z, r, h_tilde = cache[t]
        # h = (1-z)*h_tilde + z*h_prev
        dh_tilde = dh * (1 - z)
        dz = dh * (h_prev - h_tilde)
        dh_prev = dh * z

        # h_tilde = tanh(x@Wh + (r*h_prev)@Uh + bh)
        dtanh = dh_tilde * (1 - h_tilde**2)
        dWh += x.T @ dtanh
        dbh += dtanh.sum(0)
        dUh += (r * h_prev).T @ dtanh
        dr = (dtanh @ Uh.T) * h_prev
        dh_prev += (dtanh @ Uh.T) * r

        # z = sigmoid(x@Wz + h_prev@Uz + bz)
        dz_sig = dz * z * (1 - z)
        dWz += x.T @ dz_sig
        dbz += dz_sig.sum(0)
        dUz += h_prev.T @ dz_sig
        dh_prev += dz_sig @ Uz.T

        # r = sigmoid(x@Wr + h_prev@Ur + br)
        dr_sig = dr * r * (1 - r)
        dWr += x.T @ dr_sig
        dbr += dr_sig.sum(0)
        dUr += h_prev.T @ dr_sig
        dh_prev += dr_sig @ Ur.T

        dh = dh_prev
    return (dWz, dWr, dWh, dUz, dUr, dUh, dbz, dbr, dbh), dh

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X_bytes.shape[0]

    rng = np.random.default_rng(SEED)
    # Embedding: 256 x E
    emb = (rng.normal(0, 0.01, (256, E))).astype(np.float32)
    # GRU params
    Wz = (rng.normal(0, math.sqrt(2.0/(E+H)), (E, H))).astype(np.float32)
    Wr = (rng.normal(0, math.sqrt(2.0/(E+H)), (E, H))).astype(np.float32)
    Wh = (rng.normal(0, math.sqrt(2.0/(E+H)), (E, H))).astype(np.float32)
    Uz = (rng.normal(0, math.sqrt(2.0/(H+H)), (H, H))).astype(np.float32)
    Ur = (rng.normal(0, math.sqrt(2.0/(H+H)), (H, H))).astype(np.float32)
    Uh = (rng.normal(0, math.sqrt(2.0/(H+H)), (H, H))).astype(np.float32)
    bz = np.zeros(H, np.float32); br = np.zeros(H, np.float32); bh = np.zeros(H, np.float32)
    # Output layer
    W_out = (rng.normal(0, math.sqrt(2.0/H), (H, C))).astype(np.float32)
    b_out = np.zeros(C, np.float32)

    gru_params = [Wz, Wr, Wh, Uz, Ur, Uh, bz, br, bh]
    out_params = [W_out, b_out]
    all_params = gru_params + out_params

    # Adam state
    m = [np.zeros_like(p) for p in all_params]
    v = [np.zeros_like(p) for p in all_params]
    t = 0

    idx = np.arange(n)
    for ep in range(EPOCHS):
        rng.shuffle(idx)
        for s in range(0, n, BATCH):
            batch_idx = idx[s:s+BATCH]
            xb = X_bytes[batch_idx]          # (B, d)
            yb = y[batch_idx]
            B = len(batch_idx)
            # Embed
            x_emb = emb[xb].transpose(1,0,2)  # (d, B, E)
            h0 = np.zeros((B, H), np.float32)
            # Forward
            h_final, cache = gru_forward(x_emb, h0, gru_params)
            logits = h_final @ W_out + b_out   # (B, C)
            # Softmax + cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # Gradient on logits
            dlogits = probs.copy()
            dlogits[np.arange(B), yb] -= 1.0
            dlogits /= B
            # Backprop output
            dW_out = h_final.T @ dlogits + L2 * W_out
            db_out = dlogits.sum(0)
            dh_final = dlogits @ W_out.T
            # Backprop GRU
            gru_grads, _ = gru_backward(dh_final, cache, gru_params)
            # Adam update
            grads = list(gru_grads) + [dW_out, db_out]
            t += 1
            for i, (p, gr) in enumerate(zip(all_params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9**t)
                v_hat = v[i] / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    magic = 0x47525531  # 'GRU1'
    out = struct.pack("<5i", magic, d, E, H, C)
    out += emb.astype("<f4").tobytes()
    for p in gru_params:
        out += p.astype("<f4").tobytes()
    out += W_out.astype("<f4").tobytes()
    out += b_out.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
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

static inline float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float tanh_f(float x) { return tanhf(x); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad weights dims\n"); return 3; }

    size_t expected = 20
        + 256L * E
        + 3L * E * H + 3L * H * H + 3L * H
        + (long)H * C + C;
    if (nw != 4L * expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *emb = p; p += 256 * E;
    const float *Wz = p; p += E * H;
    const float *Wr = p; p += E * H;
    const float *Wh = p; p += E * H;
    const float *Uz = p; p += H * H;
    const float *Ur = p; p += H * H;
    const float *Uh = p; p += H * H;
    const float *bz = p; p += H;
    const float *br = p; p += H;
    const float *bh = p; p += H;
    const float *Wout = p; p += H * C;
    const float *bout = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *x_emb = malloc(E * sizeof(float));
    float *z = malloc(H * sizeof(float));
    float *r = malloc(H * sizeof(float));
    float *h_tilde = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int t = 0; t < d; t++) {
            const float *e = emb + xi[t] * E;
            // z = sigmoid(e*Wz + h*Uz + bz)
            for (int j = 0; j < H; j++) {
                float sum = bz[j];
                for (int k2 = 0; k2 < E; k2++) sum += e[k2] * Wz[k2 * H + j];
                for (int k2 = 0; k2 < H; k2++) sum += h[k2] * Uz[k2 * H + j];
                z[j] = sigmoid(sum);
            }
            // r = sigmoid(e*Wr + h*Ur + br)
            for (int j = 0; j < H; j++) {
                float sum = br[j];
                for (int k2 = 0; k2 < E; k2++) sum += e[k2] * Wr[k2 * H + j];
                for (int k2 = 0; k2 < H; k2++) sum += h[k2] * Ur[k2 * H + j];
                r[j] = sigmoid(sum);
            }
            // h_tilde = tanh(e*Wh + (r*h)*Uh + bh)
            for (int j = 0; j < H; j++) {
                float sum = bh[j];
                for (int k2 = 0; k2 < E; k2++) sum += e[k2] * Wh[k2 * H + j];
                for (int k2 = 0; k2 < H; k2++) sum += r[k2] * h[k2] * Uh[k2 * H + j];
                h_tilde[j] = tanh_f(sum);
            }
            // h = (1-z)*h_tilde + z*h
            for (int j = 0; j < H; j++) {
                h[j] = (1.0f - z[j]) * h_tilde[j] + z[j] * h[j];
            }
        }
        // Output
        for (int c = 0; c < C; c++) {
            float sum = bout[c];
            for (int j = 0; j < H; j++) sum += h[j] * Wout[j * C + c];
            logits[c] = sum;
        }
        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```