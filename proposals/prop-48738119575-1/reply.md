```hypothesis
We propose a GRU sequence model (label-gru) with embedding size 32 and hidden size 64. Character-level language modeling benefits from sequential processing with gating to capture long-range dependencies in the 16-byte context. A GRU can model non-linear interactions between characters better than n-gram smoothing. If dev accuracy does not exceed 0.5157 (Kneser-Ney baseline) or inference cost per item exceeds label-gbdt by >2×, the approach fails.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters (tuned on tinyshakespeare-like data)
E = 32          # embedding dimension
H = 64          # hidden size
LR = 1e-3
BATCH = 64
EPOCHS = 100
L2 = 1e-5
SEED = 1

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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 16)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    C = card["classes"]  # 65

    rng = np.random.default_rng(SEED)

    # Initialize weights
    emb = rng.normal(0, 0.01, (256, E)).astype(np.float32)
    # GRU weights: W (3H, E), U (3H, H), b (3H)
    W = rng.normal(0, np.sqrt(2.0 / (E + H)), (3 * H, E)).astype(np.float32)
    U = rng.normal(0, np.sqrt(2.0 / (H + H)), (3 * H, H)).astype(np.float32)
    b = np.zeros(3 * H, np.float32)
    # Output layer
    W_out = rng.normal(0, np.sqrt(2.0 / H), (H, C)).astype(np.float32)
    b_out = np.zeros(C, np.float32)

    params = [emb, W, U, b, W_out, b_out]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Fixed shuffle order for determinism
    order = rng.permutation(n)

    for epoch in range(EPOCHS):
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            if len(idx) == 0:
                continue
            x_batch = X[idx]   # (B, 16)
            y_batch = y[idx]   # (B,)
            B = x_batch.shape[0]

            # Forward pass
            x_emb = emb[x_batch]  # (B, 16, E)
            h = np.zeros((B, H), np.float32)

            # Store intermediates for backprop
            x_emb_t = []
            h_prev_list = []
            z_list = []
            r_list = []
            h_tilde_list = []
            h_list = [h]

            for step in range(16):
                x_t = x_emb[:, step, :]
                h_prev = h_list[-1]
                preact = x_t @ W.T + h_prev @ U.T + b  # (B, 3H)
                z = sigmoid(preact[:, :H])
                r = sigmoid(preact[:, H:2*H])
                h_tilde = np.tanh(preact[:, 2*H:])
                h = (1 - z) * h_prev + z * h_tilde

                x_emb_t.append(x_t)
                h_prev_list.append(h_prev)
                z_list.append(z)
                r_list.append(r)
                h_tilde_list.append(h_tilde)
                h_list.append(h)

            h_final = h_list[-1]
            logits = h_final @ W_out + b_out
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)

            # Loss (not used for gradients directly, but for monitoring)
            loss = -np.log(probs[np.arange(B), y_batch] + 1e-12).mean()
            l2_loss = L2 * sum(np.sum(p * p) for p in params)

            # Backward pass
            dlogits = probs.copy()
            dlogits[np.arange(B), y_batch] -= 1.0
            dlogits /= B

            # Output layer gradients
            dW_out = h_final.T @ dlogits
            db_out = dlogits.sum(axis=0)
            dh_next = dlogits @ W_out.T

            # Gradients for GRU and embedding
            dW = np.zeros_like(W)
            dU = np.zeros_like(U)
            db = np.zeros_like(b)
            demb = np.zeros_like(emb)

            for step in reversed(range(16)):
                h_prev = h_prev_list[step]
                z = z_list[step]
                r = r_list[step]
                h_tilde = h_tilde_list[step]
                h_t = h_list[step + 1]
                x_t = x_emb_t[step]
                x_t_idx = x_batch[:, step]

                dh = dh_next
                dz = dh * (h_tilde - h_prev)
                dh_tilde = dh * z
                dh_prev = dh * (1 - z)

                dpreact_h = dh_tilde * (1 - h_tilde ** 2)
                # Gradient through (r * h_prev) @ U_h.T
                U_h = U[2*H:3*H, :]
                d_r_hprev = dpreact_h @ U_h
                dr = d_r_hprev * h_prev
                dh_prev += d_r_hprev * r

                dpreact_z = dz * z * (1 - z)
                dpreact_r = dr * r * (1 - r)

                dpreact = np.concatenate([dpreact_z, dpreact_r, dpreact_h], axis=1)

                dW += dpreact.T @ x_t
                dU += dpreact.T @ h_prev
                db += dpreact.sum(axis=0)

                dx_t = dpreact @ W
                # Accumulate embedding gradients
                np.add.at(demb, x_t_idx, dx_t)

                dh_next = dh_prev

            # Add L2 gradients
            grads = [demb, dW, dU, db, dW_out, db_out]
            for i, p in enumerate(params):
                grads[i] += L2 * p

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights
    magic = 0x47525531  # 'GRU1'
    out = struct.pack("<4i", magic, E, H, C)
    out += emb.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += U.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f);
    fwrite(r, 1, k, f);
}

static inline float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float tanhf(float x) { return tanhf(x); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights\n"); return 3; }
    int E = hd[1], H = hd[2], C = hd[3];
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }
    int HH = 3 * H;
    long expected = 16
        + 4L * (256L * E + (long)HH * E + (long)HH * H + HH + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *emb = p; p += 256 * E;
    const float *W = p; p += HH * E;
    const float *U = p; p += HH * H;
    const float *b = p; p += HH;
    const float *W_out = p; p += H * C;
    const float *b_out = p;

    // Precompute combined embedding-W table: T[256][HH]
    float *T = malloc(256 * HH * sizeof(float));
    for (int i = 0; i < 256; i++) {
        const float *e = emb + i * E;
        float *ti = T + i * HH;
        for (int j = 0; j < HH; j++) {
            float sum = 0.0f;
            for (int k = 0; k < E; k++) sum += e[k] * W[j * E + k];
            ti[j] = sum;
        }
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(H * sizeof(float));
    float *h_prev = malloc(H * sizeof(float));
    float *preact = malloc(HH * sizeof(float));
    float *z = malloc(H * sizeof(float));
    float *r = malloc(H * sizeof(float));
    float *h_tilde = malloc(H * sizeof(float));
    float *d_r_hprev = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        memset(h, 0, H * sizeof(float));

        for (int step = 0; step < 16; step++) {
            memcpy(h_prev, h, H * sizeof(float));
            const float *ti = T + xi[step] * HH;

            // preact = ti + h_prev @ U.T + b
            for (int j = 0; j < HH; j++) {
                float sum = ti[j] + b[j];
                for (int k = 0; k < H; k++) sum += h_prev[k] * U[j * H + k];
                preact[j] = sum;
            }

            for (int j = 0; j < H; j++) z[j] = sigmoidf(preact[j]);
            for (int j = 0; j < H; j++) r[j] = sigmoidf(preact[H + j]);
            for (int j = 0; j < H; j++) h_tilde[j] = tanhf(preact[2*H + j]);
            for (int j = 0; j < H; j++) h[j] = (1 - z[j]) * h_prev[j] + z[j] * h_tilde[j];
        }

        // Output layer
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int j = 0; j < H; j++) sum += h[j] * W_out[j * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```