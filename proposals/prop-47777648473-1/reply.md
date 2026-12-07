```hypothesis
We propose label-gru: a small GRU with 32‑dim embeddings and 32 hidden units.
Character‑level language modeling benefits from sequential processing; a GRU can capture
long‑range dependencies in the 16‑byte context better than n‑gram or feedforward models.
If dev accuracy does not exceed 0.5157 (label‑kn), the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters (fixed, no tuning split used)
E, H, C = 32, 32, 65
BATCH, LR, L2, EPOCHS = 64, 1e-3, 1e-5, 20
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x): return 1.0 / (1.0 + np.exp(-x))
def dsigmoid(y): return y * (1.0 - y)
def dtanh(y): return 1.0 - y * y

def main():
    card = json.load(open(sys.argv[1]))
    # Build byte->class map from class_chars
    class_chars = card["class_chars"]
    byte_to_class = np.full(256, 255, dtype=np.uint8)
    for idx, ch in enumerate(class_chars):
        byte_to_class[ord(ch)] = idx

    # Load training data
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 16)
    y_raw = np.array([r[0] for r in records(sys.argv[3])], dtype=np.uint8)
    N = X_raw.shape[0]
    # Map to class indices
    X = byte_to_class[X_raw].astype(np.int32)
    y = byte_to_class[y_raw].astype(np.int32)

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    def xavier(fan_in, fan_out):
        return rng.uniform(-math.sqrt(6.0/(fan_in+fan_out)), math.sqrt(6.0/(fan_in+fan_out)), (fan_in, fan_out)).astype(np.float32)

    emb = xavier(65, E)
    W_z, U_z, b_z = xavier(E, H), xavier(H, H), np.zeros(H, np.float32)
    W_r, U_r, b_r = xavier(E, H), xavier(H, H), np.zeros(H, np.float32)
    W_h, U_h, b_h = xavier(E, H), xavier(H, H), np.zeros(H, np.float32)
    W_out, b_out = xavier(H, C), np.zeros(C, np.float32)

    params = [emb, W_z, U_z, b_z, W_r, U_r, b_r, W_h, U_h, b_h, W_out, b_out]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Preallocate buffers for forward/backward
    # We'll implement a simple loop over epochs and batches
    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]          # (B, 16)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward pass
            e = emb[xb]          # (B, 16, E)
            h = np.zeros((B, H), np.float32)
            # Store intermediates for backprop
            hs = np.zeros((B, 16, H), np.float32)
            zs = np.zeros((B, 16, H), np.float32)
            rs = np.zeros((B, 16, H), np.float32)
            h_tildes = np.zeros((B, 16, H), np.float32)
            for step in range(16):
                x_t = e[:, step, :]
                z = sigmoid(x_t @ W_z + h @ U_z + b_z)
                r = sigmoid(x_t @ W_r + h @ U_r + b_r)
                h_tilde = np.tanh(x_t @ W_h + (r * h) @ U_h + b_h)
                h = (1 - z) * h + z * h_tilde
                hs[:, step] = h
                zs[:, step] = z
                rs[:, step] = r
                h_tildes[:, step] = h_tilde
            logits = h @ W_out + b_out  # (B, C)
            # Softmax + cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            loss = -np.log(probs[np.arange(B), yb] + 1e-12).mean()
            # Gradient on logits
            dlogits = probs.copy()
            dlogits[np.arange(B), yb] -= 1.0
            dlogits /= B

            # Backward pass
            dW_out = hs[:, -1].T @ dlogits
            db_out = dlogits.sum(axis=0)
            dh_next = dlogits @ W_out.T  # (B, H)

            # Gradients for GRU params
            dW_z = dU_z = db_z = np.zeros_like(W_z), np.zeros_like(U_z), np.zeros_like(b_z)
            dW_r = dU_r = db_r = np.zeros_like(W_r), np.zeros_like(U_r), np.zeros_like(b_r)
            dW_h = dU_h = db_h = np.zeros_like(W_h), np.zeros_like(U_h), np.zeros_like(b_h)
            demb = np.zeros_like(emb)

            for step in reversed(range(16)):
                h_prev = hs[:, step-1] if step > 0 else np.zeros((B, H), np.float32)
                z = zs[:, step]
                r = rs[:, step]
                h_tilde = h_tildes[:, step]
                h_cur = hs[:, step]
                x_t = e[:, step, :]

                # dh_cur = dh_next + (from next step's recurrence)
                dh = dh_next
                # dh_next for previous step
                dh_next = dh * (1 - z)  # contribution to h_prev via (1-z)*h_prev
                # Gradients for z, r, h_tilde
                dz = dh * (h_tilde - h_prev)
                dr = dh * z * (h_prev @ U_h.T) * dtanh(h_tilde)  # Wait: h_tilde = tanh(x_t W_h + (r*h_prev) U_h + b_h)
                # Actually derivative of h_tilde w.r.t r: (h_prev @ U_h.T) * dtanh(h_tilde)
                dh_tilde = dh * z * dtanh(h_tilde)

                # Gate gradients
                dz_sig = dz * dsigmoid(z)
                dr_sig = dr * dsigmoid(r)

                # Accumulate param grads
                dW_z[0] += x_t.T @ dz_sig
                dU_z[0] += h_prev.T @ dz_sig
                db_z[0] += dz_sig.sum(axis=0)

                dW_r[0] += x_t.T @ dr_sig
                dU_r[0] += h_prev.T @ dr_sig
                db_r[0] += dr_sig.sum(axis=0)

                dW_h[0] += x_t.T @ dh_tilde
                dU_h[0] += (r * h_prev).T @ dh_tilde
                db_h[0] += dh_tilde.sum(axis=0)

                # Gradient w.r.t x_t (embedding)
                dx_t = (dz_sig @ W_z.T + dr_sig @ W_r.T + dh_tilde @ W_h.T)
                # Scatter to demb
                np.add.at(demb, xb[:, step], dx_t)

                # dh_next also gets contribution from r gate via h_tilde's dependence on h_prev
                dh_next += (dr_sig @ U_r.T) * h_prev  # Wait: r = sigmoid(x_t W_r + h_prev U_r + b_r), so dr_sig * U_r^T * h_prev? Actually derivative of r w.r.t h_prev is dr_sig @ U_r.T, then multiplied by h_prev? No, r is used as r * h_prev in h_tilde. We already accounted for that in dr. The derivative of h_tilde w.r.t h_prev also includes r * U_h. So:
                dh_next += r * (dh_tilde @ U_h.T)
                dh_next += dz_sig @ U_z.T
                dh_next += dr_sig @ U_r.T

            # Add L2 regularization gradients
            for p, dp in zip(params, [demb, dW_z[0], dU_z[0], db_z[0], dW_r[0], dU_r[0], db_r[0], dW_h[0], dU_h[0], db_h[0], dW_out, db_out]):
                dp += L2 * p

            # Adam update
            t += 1
            grads = [demb, dW_z[0], dU_z[0], db_z[0], dW_r[0], dU_r[0], db_r[0], dW_h[0], dU_h[0], db_h[0], dW_out, db_out]
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9**t)
                v_hat = v[i] / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    # Format: magic, E, H, C, map[256], then floats in order:
    # emb(65*E), W_z(E*H), U_z(H*H), b_z(H), W_r, U_r, b_r, W_h, U_h, b_h, W_out(H*C), b_out(C)
    magic = 0x47525531  # 'GRU1'
    float_list = [
        emb.ravel(), W_z.ravel(), U_z.ravel(), b_z,
        W_r.ravel(), U_r.ravel(), b_r,
        W_h.ravel(), U_h.ravel(), b_h,
        W_out.ravel(), b_out
    ]
    float_bytes = b"".join(arr.astype("<f4").tobytes() for arr in float_list)
    header = struct.pack("<4I", magic, E, H, C) + byte_to_class.astype("<B").tobytes()
    open(sys.argv[4], "wb").write(header + float_bytes)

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
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

static inline float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float tanh_f(float x) { return tanhf(x); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 + 256) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t *hd = (uint32_t*)wb;
    if (hd[0] != 0x47525531) { fprintf(stderr, "bad magic\n"); return 3; }
    int E = hd[1], H = hd[2], C = hd[3];
    if (C != 65) { fprintf(stderr, "unexpected class count\n"); return 3; }
    unsigned char *byte_to_class = wb + 16;
    const float *pf = (const float*)(wb + 16 + 256);
    long expected_floats = 65*E + 3*(E*H + H*H + H) + H*C + C;
    if (nw != 16 + 256 + 4L*expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    // Pointers to parameters
    const float *emb = pf; pf += 65*E;
    const float *W_z = pf; pf += E*H;
    const float *U_z = pf; pf += H*H;
    const float *b_z = pf; pf += H;
    const float *W_r = pf; pf += E*H;
    const float *U_r = pf; pf += H*H;
    const float *b_r = pf; pf += H;
    const float *W_h = pf; pf += E*H;
    const float *U_h = pf; pf += H*H;
    const float *b_h = pf; pf += H;
    const float *W_out = pf; pf += H*C;
    const float *b_out = pf;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *h_new = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *x_t_emb = malloc(E * sizeof(float));
    float *z = malloc(H * sizeof(float));
    float *r = malloc(H * sizeof(float));
    float *h_tilde = malloc(H * sizeof(float));
    float *temp = malloc(H * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        // Reset hidden state
        memset(h, 0, H * sizeof(float));

        for (int step = 0; step < 16; step++) {
            unsigned char byte = xi[step];
            int cls = byte_to_class[byte];
            if (cls == 255) cls = 0; // fallback

            // Embedding lookup
            const float *e_row = emb + cls * E;
            memcpy(x_t_emb, e_row, E * sizeof(float));

            // GRU step
            // z = sigmoid(x_t W_z + h U_z + b_z)
            for (int u = 0; u < H; u++) {
                float sum = b_z[u];
                for (int e = 0; e < E; e++) sum += x_t_emb[e] * W_z[e*H + u];
                for (int v = 0; v < H; v++) sum += h[v] * U_z[v*H + u];
                z[u] = sigmoid(sum);
            }
            // r = sigmoid(x_t W_r + h U_r + b_r)
            for (int u = 0; u < H; u++) {
                float sum = b_r[u];
                for (int e = 0; e < E; e++) sum += x_t_emb[e] * W_r[e*H + u];
                for (int v = 0; v < H; v++) sum += h[v] * U_r[v*H + u];
                r[u] = sigmoid(sum);
            }
            // h_tilde = tanh(x_t W_h + (r*h) U_h + b_h)
            for (int u = 0; u < H; u++) {
                float sum = b_h[u];
                for (int e = 0; e < E; e++) sum += x_t_emb[e] * W_h[e*H + u];
                for (int v = 0; v < H; v++) sum += r[v] * h[v] * U_h[v*H + u];
                h_tilde[u] = tanh_f(sum);
            }
            // h_new = (1-z)*h + z*h_tilde
            for (int u = 0; u < H; u++) {
                h_new[u] = (1.0f - z[u]) * h[u] + z[u] * h_tilde[u];
            }
            memcpy(h, h_new, H * sizeof(float));
        }

        // Output layer
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int u = 0; u < H; u++) sum += h[u] * W_out[u*C + c];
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