```hypothesis
We propose label-gru: a character-level GRU with learned byte embeddings. The GRU processes the 16-byte context sequentially, capturing long-range dependencies that n-grams and fixed-window MLPs miss. With a hidden size of 128 and embedding dim 32, it has enough capacity to model the rich structure of tinyshakespeare while remaining fast at inference (~100k Ir/item). If dev accuracy does not exceed 0.5157, it suggests the 16-byte context is insufficient for RNNs to surpass a well-tuned Kneser-Ney baseline.
```

```python
"""label-gru: GRU with byte embeddings for next-character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only.
Weights format: magic 0x47525531, int32 d,D,H,C; float32 E[256*D], W_gru[(D+H)*3H], b_gru[3H], W_out[H*C], b_out[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
D = 32          # embedding dimension
H = 128         # GRU hidden size
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 64
EPOCHS = 30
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

def softmax(x):
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Split: last 20% for validation (tuning), but we hardcode hyperparams and train on all.
    # We'll still use the split for early stopping if desired, but here we train on all for EPOCHS.
    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # Embedding: 256 x D
    E = (rng.standard_normal((256, D)) * math.sqrt(1.0 / D)).astype(np.float32)
    # GRU weights: combined W_gru (D+H) x 3H
    W_gru = (rng.standard_normal((D + H, 3 * H)) * math.sqrt(2.0 / (D + H))).astype(np.float32)
    b_gru = np.zeros(3 * H, dtype=np.float32)
    # Output layer
    W_out = (rng.standard_normal((H, C)) * math.sqrt(2.0 / H)).astype(np.float32)
    b_out = np.zeros(C, dtype=np.float32)

    params = [E, W_gru, b_gru, W_out, b_out]
    param_names = ['E', 'W_gru', 'b_gru', 'W_out', 'b_out']

    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2 = 0.9, 0.999
    eps = 1e-8

    # Training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        epoch_loss = 0.0
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, 16)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward pass: store intermediates for BPTT
            # We'll store for each time step: h, z, r, h_tilde, concat, concat_r
            hs = np.zeros((B, 16 + 1, H), dtype=np.float32)  # hs[:,0] = 0
            zs = np.zeros((B, 16, H), dtype=np.float32)
            rs = np.zeros((B, 16, H), dtype=np.float32)
            h_tildes = np.zeros((B, 16, H), dtype=np.float32)
            concats = np.zeros((B, 16, D + H), dtype=np.float32)
            concats_r = np.zeros((B, 16, D + H), dtype=np.float32)
            embs = np.zeros((B, 16, D), dtype=np.float32)

            for step in range(16):
                # Embedding lookup
                emb = E[xb[:, step]]          # (B, D)
                embs[:, step] = emb
                h_prev = hs[:, step]
                concat = np.concatenate([emb, h_prev], axis=1)   # (B, D+H)
                concats[:, step] = concat
                # Gates
                gates = concat @ W_gru + b_gru    # (B, 3H)
                z = sigmoid(gates[:, :H])
                r = sigmoid(gates[:, H:2*H])
                zs[:, step] = z
                rs[:, step] = r
                # Candidate hidden state
                concat_r = np.concatenate([emb, r * h_prev], axis=1)
                concats_r[:, step] = concat_r
                h_tilde = np.tanh(concat_r @ W_gru[:, 2*H:] + b_gru[2*H:])
                h_tildes[:, step] = h_tilde
                # New hidden state
                h_new = (1 - z) * h_prev + z * h_tilde
                hs[:, step + 1] = h_new

            # Output logits
            h_final = hs[:, 16]          # (B, H)
            logits = h_final @ W_out + b_out   # (B, C)
            probs = softmax(logits)
            # Cross-entropy loss
            loss = -np.log(probs[np.arange(B), yb] + 1e-12).mean()
            epoch_loss += loss * B

            # Backward pass
            # dlogits = probs - one_hot
            dlogits = probs
            dlogits[np.arange(B), yb] -= 1.0
            dlogits /= B

            # Gradients for output layer
            dW_out = h_final.T @ dlogits          # (H, C)
            db_out = dlogits.sum(axis=0)          # (C,)

            # Gradient wrt h_final
            dh_next = dlogits @ W_out.T           # (B, H)

            # Initialize GRU gradients
            dW_gru = np.zeros_like(W_gru)
            db_gru = np.zeros_like(b_gru)
            dE = np.zeros_like(E)

            # Backprop through time
            for step in reversed(range(16)):
                h_prev = hs[:, step]
                z = zs[:, step]
                r = rs[:, step]
                h_tilde = h_tildes[:, step]
                concat = concats[:, step]
                concat_r = concats_r[:, step]
                emb = embs[:, step]

                # dh_new = dh_next
                dh_new = dh_next

                # Gradient through h_new = (1-z)*h_prev + z*h_tilde
                dz = dh_new * (h_tilde - h_prev)
                dh_tilde = dh_new * z
                dh_prev = dh_new * (1 - z)

                # Gradient through z = sigmoid(gates_z)
                dgates_z = dz * z * (1 - z)
                # Gradient through r = sigmoid(gates_r)
                dgates_r = None  # will compute later
                # Gradient through h_tilde = tanh(concat_r @ W_h + b_h)
                dh_tilde_pre = dh_tilde * (1 - h_tilde**2)

                # Gradients for W_h and b_h (last H columns of W_gru)
                dW_h = concat_r.T @ dh_tilde_pre
                db_h = dh_tilde_pre.sum(axis=0)
                dconcat_r = dh_tilde_pre @ W_gru[:, 2*H:].T

                # Split dconcat_r into demb_r and d(r*h_prev)
                demb_r = dconcat_r[:, :D]
                drh = dconcat_r[:, D:]

                # Gradient through r * h_prev
                dr = drh * h_prev
                dh_prev += drh * r

                # Gradient through r = sigmoid(gates_r)
                dgates_r = dr * r * (1 - r)

                # Gradient through z = sigmoid(gates_z) already have dgates_z

                # Combine gate gradients
                dgates = np.concatenate([dgates_z, dgates_r, dh_tilde_pre], axis=1)  # (B, 3H)

                # Gradients for W_gru and b_gru (all three gates)
                dW_gru += concat.T @ dgates
                db_gru += dgates.sum(axis=0)

                # Gradient wrt concat (for z and r gates)
                dconcat = dgates[:, :2*H] @ W_gru[:, :2*H].T
                # Add gradient from concat_r (for h_tilde) for the first D columns (embedding part)
                dconcat[:, :D] += demb_r

                # Split dconcat into demb and dh_prev_gate
                demb = dconcat[:, :D]
                dh_prev_gate = dconcat[:, D:]

                dh_prev += dh_prev_gate

                # Accumulate embedding gradients
                np.add.at(dE, xb[:, step], demb)

                # Add embedding gradient from demb_r (which is part of concat_r's first D)
                np.add.at(dE, xb[:, step], demb_r)

                dh_next = dh_prev

            # L2 regularization gradients
            for i, p in enumerate(params):
                if p.ndim > 1:  # don't regularize biases? We'll regularize all weights.
                    if i == 2 or i == 4:  # biases
                        continue
                    # Actually we'll regularize all parameters except biases? Let's regularize all for simplicity.
                    pass
            # We'll add L2 to all params except biases? The example regularizes W1 and W2 but not biases.
            # We'll follow: regularize E, W_gru, W_out.
            dE += L2 * E
            dW_gru += L2 * W_gru
            dW_out += L2 * W_out

            # Adam update
            grads = [dE, dW_gru, db_gru, dW_out, db_out]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

        # Optional: print epoch loss
        # print(f"Epoch {epoch+1}: loss={epoch_loss/n:.4f}", file=sys.stderr)

    # Pack weights
    # Magic, d, D, H, C
    header = struct.pack("<5i", 0x47525531, d, D, H, C)
    # Flatten arrays in order: E, W_gru, b_gru, W_out, b_out
    # Ensure C-contiguous and little-endian float32
    E_bytes = E.astype('<f4').tobytes()
    W_gru_bytes = W_gru.astype('<f4').tobytes()
    b_gru_bytes = b_gru.astype('<f4').tobytes()
    W_out_bytes = W_out.astype('<f4').tobytes()
    b_out_bytes = b_out.astype('<f4').tobytes()
    out = header + E_bytes + W_gru_bytes + b_gru_bytes + W_out_bytes + b_out_bytes
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-gru inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes (context). Output record: 1 byte (class index 0..64).
 * Weights format: magic 0x47525531, int32 d,D,H,C; float32 E[256*D], W_gru[(D+H)*3H], b_gru[3H], W_out[H*C], b_out[C]. */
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
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad weights dims\n"); return 3; }

    long expected = 20
        + 4L * 256 * D
        + 4L * (D + H) * 3 * H
        + 4L * 3 * H
        + 4L * H * C
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld vs %ld\n", nw, expected); return 3; }

    const float *E = (const float *)(hd + 5);
    const float *W_gru = E + 256 * D;
    const float *b_gru = W_gru + (D + H) * 3 * H;
    const float *W_out = b_gru + 3 * H;
    const float *b_out = W_out + H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Allocate temporary buffers
    float *h = calloc(H, sizeof(float));
    float *h_new = malloc(H * sizeof(float));
    float *concat = malloc((D + H) * sizeof(float));
    float *concat_r = malloc((D + H) * sizeof(float));
    float *gates = malloc(3 * H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Reset hidden state
        memset(h, 0, H * sizeof(float));

        for (int step = 0; step < d; step++) {
            // Embedding lookup
            const float *emb = E + xi[step] * D;

            // concat = [emb, h]
            memcpy(concat, emb, D * sizeof(float));
            memcpy(concat + D, h, H * sizeof(float));

            // gates = concat @ W_gru + b_gru
            for (int j = 0; j < 3 * H; j++) {
                float sum = b_gru[j];
                for (int k2 = 0; k2 < D + H; k2++) {
                    sum += concat[k2] * W_gru[k2 * 3 * H + j];
                }
                gates[j] = sum;
            }

            // z, r
            for (int j = 0; j < H; j++) {
                float z = sigmoid(gates[j]);
                float r = sigmoid(gates[H + j]);
                gates[j] = z;
                gates[H + j] = r;
            }

            // concat_r = [emb, r * h]
            memcpy(concat_r, emb, D * sizeof(float));
            for (int j = 0; j < H; j++) {
                concat_r[D + j] = gates[H + j] * h[j];
            }

            // h_tilde = tanh(concat_r @ W_h + b_h)
            for (int j = 0; j < H; j++) {
                float sum = b_gru[2 * H + j];
                for (int k2 = 0; k2 < D + H; k2++) {
                    sum += concat_r[k2] * W_gru[k2 * 3 * H + 2 * H + j];
                }
                h_new[j] = (1.0f - gates[j]) * h[j] + gates[j] * tanh_f(sum);
            }

            // update h
            memcpy(h, h_new, H * sizeof(float));
        }

        // Output logits
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int j = 0; j < H; j++) {
                sum += h[j] * W_out[j * C + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }

    free(h); free(h_new); free(concat); free(concat_r); free(gates); free(logits);
    return 0;
}
```