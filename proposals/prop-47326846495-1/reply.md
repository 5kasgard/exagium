```hypothesis
A small GRU with byte embeddings (E=32, H=64) processes the 16-byte context sequentially, capturing longer-range dependencies than fixed-order n-grams. The model is trained end-to-end with cross-entropy and Adam, and should exceed Kneser-Ney's 0.5157 dev accuracy while keeping inference cost under 20k instructions/item. If dev accuracy stays below 0.51, the recurrent structure does not help for this context length.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (can be tuned on the tuning split)
E = 32          # embedding size
H = 64          # GRU hidden size
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 20

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # Embedding: 256 x E
    Emb = (rng.normal(0, 1/math.sqrt(E), (256, E))).astype(np.float32)
    # GRU weights: W_z, W_r, W_h each (E+H) x H; biases H
    Wz = (rng.normal(0, math.sqrt(2/(E+H)), (E+H, H))).astype(np.float32)
    Wr = (rng.normal(0, math.sqrt(2/(E+H)), (E+H, H))).astype(np.float32)
    Wh = (rng.normal(0, math.sqrt(2/(E+H)), (E+H, H))).astype(np.float32)
    bz = np.zeros(H, np.float32)
    br = np.zeros(H, np.float32)
    bh = np.zeros(H, np.float32)
    # Output layer: H x C
    Wo = (rng.normal(0, 1/math.sqrt(H), (H, C))).astype(np.float32)
    bo = np.zeros(C, np.float32)

    params = [Emb, Wz, bz, Wr, br, Wh, bh, Wo, bo]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Precompute one-hot targets for efficiency
    Y_onehot = np.zeros((n, C), np.float32)
    Y_onehot[np.arange(n), y] = 1.0

    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]          # (B, d)
            yb = Y_onehot[idx]   # (B, C)
            B = xb.shape[0]

            # Forward pass
            # Embedding lookup: (B, d, E)
            emb_seq = Emb[xb]    # (B, d, E)
            h = np.zeros((B, H), np.float32)
            # Store intermediates for backward
            hs = [h.copy()]
            zs, rs, h_tildes = [], [], []
            concat_zs, concat_rs, concat_hs = [], [], []

            for step in range(d):
                x_t = emb_seq[:, step, :]          # (B, E)
                concat = np.concatenate([h, x_t], axis=1)  # (B, E+H)
                z_t = sigmoid(concat @ Wz + bz)    # (B, H)
                r_t = sigmoid(concat @ Wr + br)
                concat_r = np.concatenate([r_t * h, x_t], axis=1)
                h_tilde_t = np.tanh(concat_r @ Wh + bh)
                h = (1 - z_t) * h + z_t * h_tilde_t

                hs.append(h.copy())
                zs.append(z_t)
                rs.append(r_t)
                h_tildes.append(h_tilde_t)
                concat_zs.append(concat)
                concat_rs.append(concat_r)

            # Output logits
            logits = h @ Wo + bo                    # (B, C)
            # Softmax + cross-entropy gradient
            max_logits = np.max(logits, axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
            grad_logits = (probs - yb) / B          # (B, C)

            # Backward pass
            # Output layer
            grad_Wo = hs[-1].T @ grad_logits + L2 * Wo
            grad_bo = np.sum(grad_logits, axis=0)
            grad_h = grad_logits @ Wo.T             # (B, H)

            # GRU backward through time
            grad_Wz = np.zeros_like(Wz)
            grad_Wr = np.zeros_like(Wr)
            grad_Wh = np.zeros_like(Wh)
            grad_bz = np.zeros_like(bz)
            grad_br = np.zeros_like(br)
            grad_bh = np.zeros_like(bh)
            grad_Emb = np.zeros_like(Emb)

            # dh_next will accumulate gradient from next time step
            dh_next = np.zeros((B, H), np.float32)

            for step in reversed(range(d)):
                h_prev = hs[step]
                h_cur = hs[step+1]
                z_t = zs[step]
                r_t = rs[step]
                h_tilde_t = h_tildes[step]
                concat_z = concat_zs[step]
                concat_r = concat_rs[step]
                x_t = emb_seq[:, step, :]

                # Gradient wrt h_cur
                dh = grad_h + dh_next

                # h = (1-z)*h_prev + z*h_tilde
                grad_z = dh * (h_tilde_t - h_prev) * z_t * (1 - z_t)          # (B, H)
                grad_h_tilde = dh * z_t * (1 - h_tilde_t**2)                  # (B, H)
                grad_h_prev = dh * (1 - z_t)                                  # (B, H)
                # r_t * h_prev part
                grad_r = (grad_h_tilde @ Wh[:H, :].T) * h_prev * r_t * (1 - r_t)  # (B, H)
                grad_h_prev += (grad_h_tilde @ Wh[:H, :].T) * r_t             # (B, H)
                # x_t part
                grad_x_t = (grad_z @ Wz[H:, :].T) + (grad_r @ Wr[H:, :].T) + (grad_h_tilde @ Wh[H:, :].T)  # (B, E)

                # Accumulate weight gradients
                grad_Wz += concat_z.T @ grad_z
                grad_bz += np.sum(grad_z, axis=0)
                grad_Wr += concat_z.T @ grad_r
                grad_br += np.sum(grad_r, axis=0)
                grad_Wh += concat_r.T @ grad_h_tilde
                grad_bh += np.sum(grad_h_tilde, axis=0)

                # Embedding gradient
                np.add.at(grad_Emb, xb[:, step], grad_x_t)

                # Prepare for next step
                dh_next = grad_h_prev
                grad_h = np.zeros((B, H), np.float32)  # no direct loss gradient on intermediate h

            # Add L2 regularization
            grad_Wz += L2 * Wz
            grad_Wr += L2 * Wr
            grad_Wh += L2 * Wh
            grad_Wo += L2 * Wo

            # Adam update
            t += 1
            grads = [grad_Emb, grad_Wz, grad_bz, grad_Wr, grad_br, grad_Wh, grad_bh, grad_Wo, grad_bo]
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9**t)
                v_hat = v[i] / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # Magic: 0x47525531 ("GRU1")
    magic = 0x47525531
    header = struct.pack("<5i", magic, d, E, H, C)
    # Order: Emb, Wz, bz, Wr, br, Wh, bh, Wo, bo
    weight_bytes = b""
    for p in params:
        weight_bytes += p.astype("<f4").tobytes()

    with open(sys.argv[4], "wb") as f:
        f.write(header)
        f.write(weight_bytes)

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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static inline float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float tanh_f(float x) { return tanhf(x); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t*)wb;
    if (nw < 20 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    long expected = 20L + 4L * (256L*E + 3L*(E+H)*H + 3L*H + (long)H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float*)(hd + 5);
    const float *Emb = p; p += 256L * E;
    const float *Wz = p; p += (long)(E+H) * H;
    const float *bz = p; p += H;
    const float *Wr = p; p += (long)(E+H) * H;
    const float *br = p; p += H;
    const float *Wh = p; p += (long)(E+H) * H;
    const float *bh = p; p += H;
    const float *Wo = p; p += (long)H * C;
    const float *bo = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *concat = malloc((E+H) * sizeof(float));
    float *concat_r = malloc((E+H) * sizeof(float));
    float *z = malloc(H * sizeof(float));
    float *r = malloc(H * sizeof(float));
    float *h_tilde = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Reset hidden state
        memset(h, 0, H * sizeof(float));

        for (int step = 0; step < d; step++) {
            // Embedding lookup
            const float *emb = Emb + (long)xi[step] * E;
            // concat = [h, emb]
            memcpy(concat, h, H * sizeof(float));
            memcpy(concat + H, emb, E * sizeof(float));

            // z = sigmoid(concat @ Wz + bz)
            for (int j = 0; j < H; j++) {
                float sum = bz[j];
                for (int k = 0; k < E+H; k++) sum += concat[k] * Wz[(long)k * H + j];
                z[j] = sigmoid(sum);
            }
            // r = sigmoid(concat @ Wr + br)
            for (int j = 0; j < H; j++) {
                float sum = br[j];
                for (int k = 0; k < E+H; k++) sum += concat[k] * Wr[(long)k * H + j];
                r[j] = sigmoid(sum);
            }
            // concat_r = [r * h, emb]
            for (int j = 0; j < H; j++) concat_r[j] = r[j] * h[j];
            memcpy(concat_r + H, emb, E * sizeof(float));

            // h_tilde = tanh(concat_r @ Wh + bh)
            for (int j = 0; j < H; j++) {
                float sum = bh[j];
                for (int k = 0; k < E+H; k++) sum += concat_r[k] * Wh[(long)k * H + j];
                h_tilde[j] = tanh_f(sum);
            }
            // h = (1-z)*h + z*h_tilde
            for (int j = 0; j < H; j++) h[j] = (1.0f - z[j]) * h[j] + z[j] * h_tilde[j];
        }

        // Output logits
        for (int c = 0; c < C; c++) {
            float sum = bo[c];
            for (int j = 0; j < H; j++) sum += h[j] * Wo[(long)j * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(h); free(concat); free(concat_r); free(z); free(r); free(h_tilde); free(logits);
    return 0;
}
```