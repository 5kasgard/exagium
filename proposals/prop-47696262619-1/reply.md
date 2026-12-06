```hypothesis
We propose a GRU-based sequence model (label-gru) that processes the 16-byte context sequentially with a learned embedding and a gated recurrent unit. This captures sequential dependencies better than bag-of-words or n-gram models, and with a small embedding size (32) and hidden size (64) it should exceed the 0.5157 dev accuracy of label-kn while keeping inference fast (a few thousand operations per item). If dev accuracy does not beat label-kn, it would indicate that the 16-byte context is insufficient for the GRU to outperform a well-tuned Kneser-Ney baseline, or that the model capacity is too low.
```

```python
"""GRU family for next-character prediction: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Architecture: byte embedding (256 x E) -> GRU (E+H -> H) -> linear (H -> 65).
Exported weights: magic 0x47525531, E, H, C, d; float32 emb[256*E], W_z[(E+H)*H], W_r[(E+H)*H],
W_h[(H+E)*H], b_z[H], b_r[H], b_h[H], W_out[H*C], b_out[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
E = 32          # embedding size
H = 64          # hidden size
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 20

MAGIC = 0x47525531  # "GRU1"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def softmax(x):
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    emb = (rng.normal(0, 1, (256, E)) * math.sqrt(1.0 / E)).astype(np.float32)
    # GRU weights: input size for z/r is E+H, for h is H+E
    W_z = (rng.normal(0, 1, (E + H, H)) * math.sqrt(2.0 / (E + H))).astype(np.float32)
    W_r = (rng.normal(0, 1, (E + H, H)) * math.sqrt(2.0 / (E + H))).astype(np.float32)
    W_h = (rng.normal(0, 1, (H + E, H)) * math.sqrt(2.0 / (H + E))).astype(np.float32)
    b_z = np.zeros(H, np.float32)
    b_r = np.zeros(H, np.float32)
    b_h = np.zeros(H, np.float32)
    W_out = (rng.normal(0, 1, (H, C)) * math.sqrt(2.0 / H)).astype(np.float32)
    b_out = np.zeros(C, np.float32)

    params = [emb, W_z, W_r, W_h, b_z, b_r, b_h, W_out, b_out]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X_bytes[idx]          # (B, d)
            yb = y[idx]                # (B,)
            B = xb.shape[0]

            # Forward pass storage
            x_emb = np.zeros((B, d, E), np.float32)
            h_seq = np.zeros((B, d + 1, H), np.float32)  # h_seq[:, 0] = 0
            z_seq = np.zeros((B, d, H), np.float32)
            r_seq = np.zeros((B, d, H), np.float32)
            h_tilde_seq = np.zeros((B, d, H), np.float32)
            xh_seq = np.zeros((B, d, E + H), np.float32)
            xh_r_seq = np.zeros((B, d, H + E), np.float32)

            for step in range(d):
                # Embedding lookup
                x_emb[:, step] = emb[xb[:, step]]
                h_prev = h_seq[:, step]
                # Concat x and h_prev
                xh = np.concatenate([x_emb[:, step], h_prev], axis=1)  # (B, E+H)
                xh_seq[:, step] = xh
                # Gates
                z = sigmoid(xh @ W_z + b_z)
                r = sigmoid(xh @ W_r + b_r)
                z_seq[:, step] = z
                r_seq[:, step] = r
                # Candidate
                xh_r = np.concatenate([r * h_prev, x_emb[:, step]], axis=1)  # (B, H+E)
                xh_r_seq[:, step] = xh_r
                h_tilde = np.tanh(xh_r @ W_h + b_h)
                h_tilde_seq[:, step] = h_tilde
                # New hidden state
                h_next = (1 - z) * h_prev + z * h_tilde
                h_seq[:, step + 1] = h_next

            h_final = h_seq[:, -1]  # (B, H)
            logits = h_final @ W_out + b_out  # (B, C)
            probs = softmax(logits)

            # Loss and gradient on logits
            dlogits = probs
            dlogits[np.arange(B), yb] -= 1.0
            dlogits /= B

            # Gradients for output layer
            dW_out = h_final.T @ dlogits
            db_out = dlogits.sum(axis=0)
            dh = dlogits @ W_out.T  # (B, H)

            # Initialize parameter gradients
            demb = np.zeros_like(emb)
            dW_z = np.zeros_like(W_z)
            dW_r = np.zeros_like(W_r)
            dW_h = np.zeros_like(W_h)
            db_z = np.zeros_like(b_z)
            db_r = np.zeros_like(b_r)
            db_h = np.zeros_like(b_h)

            dh_next = dh
            for step in reversed(range(d)):
                h_prev = h_seq[:, step]
                z = z_seq[:, step]
                r = r_seq[:, step]
                h_tilde = h_tilde_seq[:, step]
                xh_r = xh_r_seq[:, step]
                xh = xh_seq[:, step]
                x_e = x_emb[:, step]

                # h_t = (1-z)*h_prev + z*h_tilde
                dh_prev = dh_next * (1 - z)
                dh_tilde = dh_next * z
                dz = dh_next * (h_tilde - h_prev)

                # h_tilde = tanh(xh_r @ W_h + b_h)
                dtanh = (1 - h_tilde**2) * dh_tilde
                dW_h += xh_r.T @ dtanh
                db_h += dtanh.sum(axis=0)
                dxh_r = dtanh @ W_h.T

                # xh_r = concat(r * h_prev, x_e)
                d_rh = dxh_r[:, :H]
                dx_e = dxh_r[:, H:]
                dh_prev += d_rh * r
                dr = d_rh * h_prev

                # r = sigmoid(xh @ W_r + b_r)
                dsig_r = r * (1 - r) * dr
                dW_r += xh.T @ dsig_r
                db_r += dsig_r.sum(axis=0)
                dxh = dsig_r @ W_r.T

                # z = sigmoid(xh @ W_z + b_z)
                dsig_z = z * (1 - z) * dz
                dW_z += xh.T @ dsig_z
                db_z += dsig_z.sum(axis=0)
                dxh += dsig_z @ W_z.T

                # xh = concat(x_e, h_prev)
                dx_e += dxh[:, :E]
                dh_prev += dxh[:, E:]

                # Accumulate embedding gradients
                np.add.at(demb, xb[:, step], dx_e)

                dh_next = dh_prev

            # L2 regularization gradients (only on weights, not biases)
            dW_z += L2 * W_z
            dW_r += L2 * W_r
            dW_h += L2 * W_h
            dW_out += L2 * W_out
            demb += L2 * emb

            # Adam update
            grads = [demb, dW_z, dW_r, dW_h, db_z, db_r, db_h, dW_out, db_out]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    out = struct.pack("<5i", MAGIC, E, H, C, d)
    out += emb.astype("<f4").tobytes()
    out += W_z.astype("<f4").tobytes()
    out += W_r.astype("<f4").tobytes()
    out += W_h.astype("<f4").tobytes()
    out += b_z.astype("<f4").tobytes()
    out += b_r.astype("<f4").tobytes()
    out += b_h.astype("<f4").tobytes()
    out += W_out.astype("<f4").tobytes()
    out += b_out.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* GRU inference: ./infer weights.bin in.rec N
 * Input: N records of 16 bytes each. Output: N records of 1 byte (class index). */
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

static inline float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x47525531) { fprintf(stderr, "bad magic\n"); return 3; }
    int E = hd[1], H = hd[2], C = hd[3], d = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }

    size_t expected = 20
        + 256 * E * 4
        + (E + H) * H * 4 * 3   /* W_z, W_r, W_h */
        + H * 4 * 3             /* b_z, b_r, b_h */
        + H * C * 4             /* W_out */
        + C * 4;                /* b_out */
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *emb = p; p += 256 * E;
    const float *W_z = p; p += (E + H) * H;
    const float *W_r = p; p += (E + H) * H;
    const float *W_h = p; p += (H + E) * H;
    const float *b_z = p; p += H;
    const float *b_r = p; p += H;
    const float *b_h = p; p += H;
    const float *W_out = p; p += H * C;
    const float *b_out = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *h_new = malloc(H * sizeof(float));
    float *xh = malloc((E + H) * sizeof(float));
    float *xh_r = malloc((H + E) * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            unsigned char byte = xi[step];
            const float *e = emb + byte * E;

            // xh = concat(e, h)
            memcpy(xh, e, E * sizeof(float));
            memcpy(xh + E, h, H * sizeof(float));

            // z = sigmoid(xh * W_z + b_z)
            for (int j = 0; j < H; j++) {
                float sum = b_z[j];
                for (int k = 0; k < E + H; k++) sum += xh[k] * W_z[k * H + j];
                xh_r[j] = sigmoidf(sum);  // reuse xh_r as z temporarily
            }
            // r = sigmoid(xh * W_r + b_r)
            for (int j = 0; j < H; j++) {
                float sum = b_r[j];
                for (int k = 0; k < E + H; k++) sum += xh[k] * W_r[k * H + j];
                h_new[j] = sigmoidf(sum);  // reuse h_new as r temporarily
            }
            // xh_r = concat(r * h, e)
            for (int j = 0; j < H; j++) xh_r[j] = h_new[j] * h[j];
            memcpy(xh_r + H, e, E * sizeof(float));

            // h_tilde = tanh(xh_r * W_h + b_h)
            for (int j = 0; j < H; j++) {
                float sum = b_h[j];
                for (int k = 0; k < H + E; k++) sum += xh_r[k] * W_h[k * H + j];
                h_new[j] = tanhf(sum);
            }
            // h = (1 - z) * h + z * h_tilde
            for (int j = 0; j < H; j++) {
                float z = xh_r[j];  // z stored in xh_r[0..H-1]
                float r = h_new[j]; // h_tilde stored in h_new
                h[j] = (1 - z) * h[j] + z * r;
            }
        }

        // logits = h * W_out + b_out
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int j = 0; j < H; j++) sum += h[j] * W_out[j * C + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }

    free(h); free(h_new); free(xh); free(xh_r); free(logits);
    if (x) free(x); free(wb);
    return 0;
}
```