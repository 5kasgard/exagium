```hypothesis
Family: label-gru (small GRU with shared byte embeddings).
Why: The task is character-level language modeling with 16-byte context. A GRU processes the sequence in order, capturing positional interactions that bag-of-positions models (label-linear, label-mlp*) miss. Shared embeddings (256→E) plus a GRU (E→H) and a linear head (H→65) are compact and fast at inference. With E=32, H=64 the model has ~60k parameters, fits in cache, and should surpass the 0.5157 of label-kn (a strong n-gram baseline) because it learns distributed representations and longer-range dependencies.
Failure signal: If dev accuracy stays ≤0.5157 or inference cost exceeds label-kn by >2×, the family does not deliver.
```

```python
"""label-gru: GRU with shared byte embeddings for next-char prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Weights format (little-endian):
  uint32 magic=0x47525531, d=16, E=32, H=64, C=65
  float32 emb[256*E]
  float32 Wz[(E+H)*H], Wr[(E+H)*H], Wh[(E+H)*H]
  float32 bz[H], br[H], bh[H]
  float32 Wy[H*C], by[C]
"""
import json, math, struct, sys

import numpy as np

# Hyperparameters (tuned on tuning split)
E = 32          # embedding size
H = 64          # GRU hidden size
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 128
EPOCHS = 30
CLIP = 1.0

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def gru_forward(x, h, params):
    # x: (B, E), h: (B, H)
    Wz, Wr, Wh, bz, br, bh = params
    xh = np.concatenate([x, h], axis=1)          # (B, E+H)
    z = sigmoid(xh @ Wz + bz)
    r = sigmoid(xh @ Wr + br)
    h_tilde = np.tanh(np.concatenate([x, r*h], axis=1) @ Wh + bh)
    h_new = (1 - z) * h + z * h_tilde
    return h_new, (xh, z, r, h_tilde)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]        # 16
    C = card["classes"]               # 65
    X_recs = records(sys.argv[2])     # list of 16-byte contexts
    y_recs = records(sys.argv[3])     # list of 1-byte labels
    X = np.frombuffer(b"".join(X_recs), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in y_recs], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    emb = rng.normal(0, 0.02, (256, E)).astype(np.float32)
    # GRU weights: (E+H, H) each
    scale = math.sqrt(2.0 / (E + H))
    Wz = (rng.normal(0, scale, (E+H, H))).astype(np.float32)
    Wr = (rng.normal(0, scale, (E+H, H))).astype(np.float32)
    Wh = (rng.normal(0, scale, (E+H, H))).astype(np.float32)
    bz = np.zeros(H, np.float32)
    br = np.zeros(H, np.float32)
    bh = np.zeros(H, np.float32)
    # Output layer
    Wy = (rng.normal(0, math.sqrt(2.0/H), (H, C))).astype(np.float32)
    by = np.zeros(C, np.float32)

    params = [emb, Wz, Wr, Wh, bz, br, bh, Wy, by]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]                 # (B, d)
            yb = y[idx]                 # (B,)
            B = xb.shape[0]

            # Forward pass through sequence
            h = np.zeros((B, H), np.float32)
            cache = []                  # per timestep: (x_t, h_prev, xh, z, r, h_tilde)
            for t_step in range(d):
                x_t = emb[xb[:, t_step]]        # (B, E)
                h_new, cached = gru_forward(x_t, h, (Wz, Wr, Wh, bz, br, bh))
                cache.append((x_t, h, cached))
                h = h_new

            # Output logits
            logits = h @ Wy + by                # (B, C)
            # Softmax + cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            loss = -np.log(probs[np.arange(B), yb] + 1e-12).mean()
            # L2 regularization
            l2_loss = L2 * sum((p*p).sum() for p in params)
            loss += l2_loss

            # Backward
            dlogits = probs.copy()
            dlogits[np.arange(B), yb] -= 1.0
            dlogits /= B

            dWy = h.T @ dlogits + 2*L2*Wy
            dby = dlogits.sum(axis=0)

            dh = dlogits @ Wy.T                 # (B, H)

            # Initialize gradients
            dWz = np.zeros_like(Wz); dWr = np.zeros_like(Wr); dWh = np.zeros_like(Wh)
            dbz = np.zeros_like(bz); dbr = np.zeros_like(br); dbh = np.zeros_like(bh)
            demb = np.zeros_like(emb)

            # Backprop through time
            for t_step in reversed(range(d)):
                x_t, h_prev, (xh, z, r, h_tilde) = cache[t_step]
                # h_new = (1-z)*h_prev + z*h_tilde
                dh_tilde = dh * z
                dz = dh * (h_tilde - h_prev)

                # h_tilde = tanh([x_t, r*h_prev] @ Wh + bh)
                dh_tilde_raw = dh_tilde * (1 - h_tilde*h_tilde)
                dWh += np.concatenate([x_t, r*h_prev], axis=1).T @ dh_tilde_raw + 2*L2*Wh
                dbh += dh_tilde_raw.sum(axis=0)
                d_xh_part = dh_tilde_raw @ Wh.T          # (B, E+H)
                dx_t_3 = d_xh_part[:, :E]
                d_rh = d_xh_part[:, E:]

                # r*h_prev
                dr = d_rh * h_prev
                dh_prev_from_r = d_rh * r

                # z = sigmoid(xh @ Wz + bz)
                dz_raw = dz * z * (1-z)
                dWz += xh.T @ dz_raw + 2*L2*Wz
                dbz += dz_raw.sum(axis=0)
                d_xh_part2 = dz_raw @ Wz.T

                # r = sigmoid(xh @ Wr + br)
                dr_raw = dr * r * (1-r)
                dWr += xh.T @ dr_raw + 2*L2*Wr
                dbr += dr_raw.sum(axis=0)
                d_xh_part3 = dr_raw @ Wr.T

                # Combine gradients on xh = [x_t, h_prev]
                dxh = d_xh_part + d_xh_part2 + d_xh_part3
                dx_t_1 = dxh[:, :E]
                dh_prev_1 = dxh[:, E:]

                dh += dh_prev_1 + dh_prev_from_r
                dx_t = dx_t_1 + dx_t_3

                # Accumulate embedding gradients
                np.add.at(demb, xb[:, t_step], dx_t)

            # Adam update
            grads = [demb, dWz, dWr, dWh, dbz, dbr, dbh, dWy, dby]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9*m[i] + 0.1*g
                v[i] = 0.999*v[i] + 0.001*g*g
                m_hat = m[i] / (1 - 0.9**t)
                v_hat = v[i] / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    out = struct.pack("<5I", 0x47525531, d, E, H, C)
    out += emb.astype("<f4").tobytes()
    out += Wz.astype("<f4").tobytes()
    out += Wr.astype("<f4").tobytes()
    out += Wh.astype("<f4").tobytes()
    out += bz.astype("<f4").tobytes()
    out += br.astype("<f4").tobytes()
    out += bh.astype("<f4").tobytes()
    out += Wy.astype("<f4").tobytes()
    out += by.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-gru inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index 0..64). */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

static inline float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float tanh_f(float x) { return tanhf(x); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t expected = 20 +
        4UL*256*E +                    // emb
        4UL*(E+H)*H*3 +                // Wz,Wr,Wh
        4UL*H*3 +                      // bz,br,bh
        4UL*H*C +                      // Wy
        4UL*C;                         // by
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *emb = p; p += 256*E;
    const float *Wz = p; p += (E+H)*H;
    const float *Wr = p; p += (E+H)*H;
    const float *Wh = p; p += (E+H)*H;
    const float *bz = p; p += H;
    const float *br = p; p += H;
    const float *bh = p; p += H;
    const float *Wy = p; p += H*C;
    const float *by = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *xh = malloc((E+H)*sizeof(float));
    float *logits = malloc(C*sizeof(float));
    float *probs = malloc(C*sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, H*sizeof(float));
        for (int t = 0; t < d; t++) {
            const float *e = emb + xi[t]*E;
            // xh = [e, h]
            memcpy(xh, e, E*sizeof(float));
            memcpy(xh+E, h, H*sizeof(float));
            // z = sigmoid(xh*Wz + bz)
            float z[H], r[H], h_tilde[H];
            for (int j = 0; j < H; j++) {
                float sum_z = bz[j], sum_r = br[j];
                for (int k2 = 0; k2 < E+H; k2++) {
                    sum_z += xh[k2] * Wz[k2*H + j];
                    sum_r += xh[k2] * Wr[k2*H + j];
                }
                z[j] = sigmoid(sum_z);
                r[j] = sigmoid(sum_r);
            }
            // h_tilde = tanh([e, r*h] * Wh + bh)
            for (int j = 0; j < H; j++) {
                float sum = bh[j];
                for (int k2 = 0; k2 < E; k2++) sum += e[k2] * Wh[k2*H + j];
                for (int k2 = 0; k2 < H; k2++) sum += r[k2]*h[k2] * Wh[(E+k2)*H + j];
                h_tilde[j] = tanh_f(sum);
            }
            // h = (1-z)*h + z*h_tilde
            for (int j = 0; j < H; j++) h[j] = (1-z[j])*h[j] + z[j]*h_tilde[j];
        }
        // logits = h*Wy + by
        for (int c = 0; c < C; c++) {
            float sum = by[c];
            for (int j = 0; j < H; j++) sum += h[j] * Wy[j*C + c];
            logits[c] = sum;
        }
        // softmax + argmax
        float maxl = logits[0];
        for (int c = 1; c < C; c++) if (logits[c] > maxl) maxl = logits[c];
        float sumexp = 0;
        for (int c = 0; c < C; c++) { probs[c] = expf(logits[c]-maxl); sumexp += probs[c]; }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (probs[c] > probs[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    free(h); free(xh); free(logits); free(probs);
    return 0;
}
```