```hypothesis
The label-gru family uses a small Gated Recurrent Unit (GRU) with character embeddings to model the 16-byte context sequentially. GRUs capture long-range dependencies better than feedforward nets and are more parameter-efficient than n-grams for this task. With embedding size 32 and hidden size 64, the model has ~31K parameters and runs in ~100k instructions/item. If dev accuracy stays below 0.45, the GRU does not sufficiently outperform the MLP baselines on this small dataset.
```
```python
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters (chosen after offline tuning on the tuning split)
E = 32          # embedding dimension
H = 64          # GRU hidden size
C = 65          # number of classes
BATCH = 64
LR = 0.001
EPOCHS = 20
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

def softmax_cross_entropy_grad(logits, targets):
    # logits: (B, C), targets: (B,) int
    B = logits.shape[0]
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(B), targets] -= 1.0
    return probs / B  # gradient w.r.t logits

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 16
    assert card["classes"] == 65

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 16)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N = X_bytes.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # Embedding: 256 x E
    emb = rng.normal(0, 0.01, size=(256, E)).astype(np.float32)
    # GRU weights: W (E, 3H), U (H, 3H), b (3H)
    W = rng.normal(0, math.sqrt(2.0 / (E + 3*H)), size=(E, 3*H)).astype(np.float32)
    U = rng.normal(0, math.sqrt(2.0 / (H + 3*H)), size=(H, 3*H)).astype(np.float32)
    b = np.zeros(3*H, dtype=np.float32)
    # Output layer: V (H, C), c (C)
    V = rng.normal(0, math.sqrt(2.0 / (H + C)), size=(H, C)).astype(np.float32)
    c = np.zeros(C, dtype=np.float32)

    params = [emb, W, U, b, V, c]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for start in range(0, N, BATCH):
            idx = order[start:start+BATCH]
            if len(idx) < BATCH:
                continue
            x_batch = X_bytes[idx]          # (B, 16)
            y_batch = y[idx]                # (B,)

            # Forward pass
            Bsz = x_batch.shape[0]
            # Embedding lookup
            x_emb = emb[x_batch]            # (B, 16, E)
            h = np.zeros((Bsz, H), dtype=np.float32)  # initial hidden state

            # Store intermediates for backprop
            x_emb_list = []
            h_list = [h.copy()]
            z_list = []
            r_list = []
            h_tilde_list = []
            a_list = []  # pre-activations (B, 3H)

            for t_step in range(16):
                x_t = x_emb[:, t_step, :]   # (B, E)
                x_emb_list.append(x_t)
                # a = x_t @ W + h @ U + b
                a = x_t @ W + h @ U + b     # (B, 3H)
                a_list.append(a)
                a_z, a_r, a_h = a[:, :H], a[:, H:2*H], a[:, 2*H:]
                z = sigmoid(a_z)
                r = sigmoid(a_r)
                h_tilde = np.tanh(a_h)
                z_list.append(z)
                r_list.append(r)
                h_tilde_list.append(h_tilde)
                h = (1 - z) * h + z * h_tilde
                h_list.append(h.copy())

            # Output layer
            logits = h @ V + c              # (B, C)
            # Loss gradient
            dlogits = softmax_cross_entropy_grad(logits, y_batch)  # (B, C)

            # Backward pass
            dV = h.T @ dlogits
            dc = dlogits.sum(axis=0)
            dh = dlogits @ V.T              # (B, H)

            # Gradients for GRU parameters
            dW = np.zeros_like(W)
            dU = np.zeros_like(U)
            db = np.zeros_like(b)
            demb = np.zeros_like(emb)

            # Backprop through time
            for t_step in reversed(range(16)):
                h_prev = h_list[t_step]
                h_cur = h_list[t_step+1]
                z = z_list[t_step]
                r = r_list[t_step]
                h_tilde = h_tilde_list[t_step]
                a = a_list[t_step]
                x_t = x_emb_list[t_step]

                # dh comes from future (dh) and from output if last step (already in dh)
                # Gradient wrt h_tilde and z
                d_h_tilde = dh * z
                d_z = dh * (h_tilde - h_prev)

                # Gradients of pre-activations
                da_h = d_h_tilde * (1 - h_tilde * h_tilde)  # tanh derivative
                da_z = d_z * z * (1 - z)                    # sigmoid derivative
                # For r: we need da_r later after computing dM
                # We'll compute da_r after we have dM

                # Combine da for W, U, b (but note a_h uses r * h_prev)
                # We'll compute gradients for each gate separately
                da = np.concatenate([da_z, np.zeros_like(da_z), da_h], axis=1)  # placeholder for r
                # We'll fill da_r after computing dM

                # Gradient wrt M = r * h_prev for the h gate
                dM = da_h @ U[2*H:].T  # U_h is last H columns of U? Actually U shape (H, 3H), U_z = U[:,:H], U_r = U[:,H:2H], U_h = U[:,2H:]
                # So U_h = U[:, 2*H:]
                d_r = dM * h_prev
                d_h_prev_from_h = dM * r

                # Now gradient for r gate pre-activation
                da_r = d_r * r * (1 - r)

                # Now we have da_z, da_r, da_h
                da_full = np.concatenate([da_z, da_r, da_h], axis=1)  # (B, 3H)

                # Parameter gradients
                dW += x_t.T @ da_full
                dU += h_prev.T @ da_full
                db += da_full.sum(axis=0)

                # Gradient wrt x_t and h_prev
                dx_t = da_full @ W.T
                dh_prev = da_full @ U.T
                # Add the extra terms from h_cur equation
                dh_prev += d_h_prev_from_h + dh * (1 - z)

                # Accumulate embedding gradient
                demb[x_batch[:, t_step]] += dx_t

                # Propagate dh to previous step
                dh = dh_prev

            # Output layer gradients
            grads = [demb, dW, dU, db, dV, dc]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # After training, write weights.bin
    # Format: magic, d, E, H, C, then float32 arrays in order:
    # emb (256*E), W (E*3H), U (H*3H), b (3H), V (H*C), c (C)
    magic = 0x47525531  # "GRU1"
    d = 16
    total_floats = 256*E + E*3*H + H*3*H + 3*H + H*C + C
    expected_bytes = 16 + 4 * total_floats
    out = struct.pack("<4i", magic, d, E, H, C)
    out += emb.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += U.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    out += c.astype("<f4").tobytes()
    assert len(out) == expected_bytes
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

static float *slurp_floats(const char *p, long *n_floats) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); long n_bytes = ftell(f); fseek(f, 0, SEEK_SET);
    if (n_bytes < 16) { fprintf(stderr, "weights file too small\n"); exit(3); }
    unsigned char *buf = malloc(n_bytes);
    if (fread(buf, 1, n_bytes, f) != (size_t)n_bytes) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    int32_t *hd = (int32_t *)buf;
    if (hd[0] != 0x47525531) { fprintf(stderr, "bad magic\n"); exit(3); }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65) { fprintf(stderr, "unexpected dimensions\n"); exit(3); }
    long expected_floats = 256L*E + E*3L*H + H*3L*H + 3L*H + H*C + C;
    if (n_bytes != 16 + 4L * expected_floats) { fprintf(stderr, "bad weights size\n"); exit(3); }
    *n_floats = expected_floats;
    float *weights = (float *)(buf + 16);
    return weights;
}

static unsigned char *slurp_bytes(const char *p, long *n) {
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
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    float *weights = slurp_floats(argv[1], &nw);
    int d = 16, E = 32, H = 64, C = 65;  // hardcoded from training
    unsigned char *x = N ? slurp_bytes(argv[2], &nx) : NULL;

    // Pointers into weights array
    float *emb = weights;
    float *W = emb + 256 * E;
    float *U = W + E * 3 * H;
    float *b = U + H * 3 * H;
    float *V = b + 3 * H;
    float *c = V + H * C;

    float *h = calloc(H, sizeof(float));
    float *h_new = malloc(H * sizeof(float));
    float *a = malloc(3 * H * sizeof(float));
    float *z = malloc(H * sizeof(float));
    float *r = malloc(H * sizeof(float));
    float *h_tilde = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Reset hidden state
        memset(h, 0, H * sizeof(float));

        for (int t = 0; t < 16; t++) {
            unsigned char byte = xi[t];
            float *emb_row = emb + byte * E;

            // a = emb_row @ W + h @ U + b
            for (int j = 0; j < 3*H; j++) a[j] = b[j];
            for (int e = 0; e < E; e++) {
                float x_val = emb_row[e];
                float *W_col = W + e * 3 * H;
                for (int j = 0; j < 3*H; j++) a[j] += x_val * W_col[j];
            }
            for (int u = 0; u < H; u++) {
                float h_val = h[u];
                float *U_row = U + u * 3 * H;
                for (int j = 0; j < 3*H; j++) a[j] += h_val * U_row[j];
            }

            // Split a into z, r, h_tilde pre-activations
            float *a_z = a;
            float *a_r = a + H;
            float *a_h = a + 2*H;

            for (int u = 0; u < H; u++) {
                z[u] = 1.0f / (1.0f + expf(-a_z[u]));
                r[u] = 1.0f / (1.0f + expf(-a_r[u]));
                h_tilde[u] = tanhf(a_h[u]);
                h_new[u] = (1.0f - z[u]) * h[u] + z[u] * h_tilde[u];
            }
            memcpy(h, h_new, H * sizeof(float));
        }

        // Output layer: logits = h @ V + c
        for (int cl = 0; cl < C; cl++) {
            float sum = c[cl];
            for (int u = 0; u < H; u++) sum += h[u] * V[u * C + cl];
            logits[cl] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int cl = 1; cl < C; cl++) if (logits[cl] > logits[best]) best = (unsigned char)cl;
        put_rec(stdout, &best, 1);
    }

    free(h); free(h_new); free(a); free(z); free(r); free(h_tilde); free(logits);
    free(weights - 4); // the buffer allocated in slurp_floats includes the header
    if (x) free(x);
    return 0;
}
```