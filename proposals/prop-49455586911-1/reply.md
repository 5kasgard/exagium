```hypothesis
A character-level GRU with byte embeddings (label-gru) should capture sequential dependencies better than n-gram models. The fixed 16-byte context is short enough for a GRU to model long-range patterns without vanishing gradients. If dev accuracy does not exceed 0.5157 (label-kn) or inference cost exceeds 50k instructions/item, the approach fails.
```

```python
"""label-gru: Character-level GRU with byte embeddings for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters
E = 32          # embedding dimension
H = 64          # GRU hidden size
BATCH = 64
LR = 1e-3
L2 = 1e-4
EPOCHS = 50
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

def dsigmoid(y):
    return y * (1.0 - y)

def dtanh(y):
    return 1.0 - y * y

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters (float32)
    # Embedding: 256 x E
    Emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / (256 + E))).astype(np.float32)
    # GRU weights
    def init_pair(fan_in, fan_out):
        W = (rng.uniform(-1, 1, (fan_in, fan_out)) * math.sqrt(6.0 / (fan_in + fan_out))).astype(np.float32)
        U = (rng.uniform(-1, 1, (fan_out, fan_out)) * math.sqrt(6.0 / (2 * fan_out))).astype(np.float32)
        b = np.zeros(fan_out, np.float32)
        return W, U, b
    Wz, Uz, bz = init_pair(E, H)
    Wr, Ur, br = init_pair(E, H)
    Wh, Uh, bh = init_pair(E, H)
    # Output layer
    Wy = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / (H + C))).astype(np.float32)
    by = np.zeros(C, np.float32)

    params = [Emb, Wz, Uz, bz, Wr, Ur, br, Wh, Uh, bh, Wy, by]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Pre-allocate buffers for forward pass (max batch size)
    # We'll allocate inside the loop for simplicity; batch size is small.

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            B = len(idx)
            x = X_bytes[idx]          # (B, d) uint8
            yy = y[idx]               # (B,)

            # ----- Forward -----
            # Embedding lookup
            emb_x = Emb[x]            # (B, d, E)
            # GRU initial hidden state
            h = np.zeros((B, H), np.float32)
            # Store intermediates for backward
            zs, rs, h_tildes, hs = [], [], [], [h.copy()]
            pre_z, pre_r, pre_h = [], [], []

            for step in range(d):
                x_t = emb_x[:, step, :]          # (B, E)
                # Update gate
                z_pre = x_t @ Wz + h @ Uz + bz
                z_t = sigmoid(z_pre)
                # Reset gate
                r_pre = x_t @ Wr + h @ Ur + br
                r_t = sigmoid(r_pre)
                # Candidate hidden
                h_pre = x_t @ Wh + (r_t * h) @ Uh + bh
                h_tilde = np.tanh(h_pre)
                # New hidden
                h = (1 - z_t) * h + z_t * h_tilde

                zs.append(z_t); rs.append(r_t); h_tildes.append(h_tilde); hs.append(h.copy())
                pre_z.append(z_pre); pre_r.append(r_pre); pre_h.append(h_pre)

            # Output logits
            logits = h @ Wy + by                    # (B, C)
            # Softmax + cross-entropy
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            loss = -np.log(probs[np.arange(B), yy] + 1e-12).mean()

            # ----- Backward -----
            # Gradient of loss w.r.t logits
            dlogits = probs.copy()
            dlogits[np.arange(B), yy] -= 1.0
            dlogits /= B

            # Output layer grads
            dWy = hs[-1].T @ dlogits
            dby = dlogits.sum(axis=0)
            dh = dlogits @ Wy.T                     # (B, H)

            # Initialize parameter grads
            dEmb = np.zeros_like(Emb)
            dWz = np.zeros_like(Wz); dUz = np.zeros_like(Uz); dbz = np.zeros_like(bz)
            dWr = np.zeros_like(Wr); dUr = np.zeros_like(Ur); dbr = np.zeros_like(br)
            dWh = np.zeros_like(Wh); dUh = np.zeros_like(Uh); dbh = np.zeros_like(bh)

            # Backprop through time
            for step in reversed(range(d)):
                z_t = zs[step]; r_t = rs[step]; h_tilde = h_tildes[step]
                h_prev = hs[step]
                z_pre = pre_z[step]; r_pre = pre_r[step]; h_pre = pre_h[step]
                x_t = emb_x[:, step, :]

                # Gradients w.r.t h_t components
                dh_tilde = dh * z_t
                dz_t = dh * (h_tilde - h_prev)
                dh_prev = dh * (1 - z_t)

                # Activation derivatives
                dz_pre = dz_t * dsigmoid(z_t)
                dr_pre = (dh_tilde * dtanh(h_tilde) @ Uh.T) * (r_t * (1 - r_t))  # Wait: need to compute properly
                # Let's recompute carefully:
                # h_tilde = tanh(h_pre), h_pre = x_t @ Wh + (r_t * h_prev) @ Uh + bh
                # dh_pre = dh_tilde * (1 - h_tilde^2)
                dh_pre = dh_tilde * dtanh(h_tilde)
                # gradients for Wh, bh, Uh, and r_t, h_prev
                dWh += x_t.T @ dh_pre
                dbh += dh_pre.sum(axis=0)
                dUh += (r_t * h_prev).T @ dh_pre
                # gradient w.r.t (r_t * h_prev)
                d_rh = dh_pre @ Uh.T
                # gradient w.r.t r_t
                dr_t = (d_rh * h_prev).sum(axis=1)  # (B,)
                # gradient w.r.t h_prev from this path
                dh_prev += d_rh * r_t

                # Now add gradient from reset gate
                dr_pre = dr_t * dsigmoid(r_t)
                dWr += x_t.T @ dr_pre
                dbr += dr_pre.sum(axis=0)
                dUr += h_prev.T @ dr_pre
                dh_prev += dr_pre @ Ur.T

                # Update gate gradients
                dz_pre = dz_t * dsigmoid(z_t)
                dWz += x_t.T @ dz_pre
                dbz += dz_pre.sum(axis=0)
                dUz += h_prev.T @ dz_pre
                dh_prev += dz_pre @ Uz.T

                # Embedding gradient for this step
                dx_t = (dz_pre @ Wz.T) + (dr_pre @ Wr.T) + (dh_pre @ Wh.T)
                # Scatter into dEmb
                np.add.at(dEmb, x[:, step], dx_t)

                dh = dh_prev

            # L2 regularization gradients
            for p, dp in zip(params, [dEmb, dWz, dUz, dbz, dWr, dUr, dbr, dWh, dUh, dbh, dWy, dby]):
                if p.ndim > 1:  # don't regularize biases
                    dp += L2 * p

            # Adam update
            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8
            grads = [dEmb, dWz, dUz, dbz, dWr, dUr, dbr, dWh, dUh, dbh, dWy, dby]
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # ----- Export weights -----
    # Magic: 0x47525531 ('GRU1'), d, E, H, C
    header = struct.pack("<5i", 0x47525531, d, E, H, C)
    out = header
    out += Emb.astype("<f4").tobytes()
    out += Wz.astype("<f4").tobytes() + Uz.astype("<f4").tobytes() + bz.astype("<f4").tobytes()
    out += Wr.astype("<f4").tobytes() + Ur.astype("<f4").tobytes() + br.astype("<f4").tobytes()
    out += Wh.astype("<f4").tobytes() + Uh.astype("<f4").tobytes() + bh.astype("<f4").tobytes()
    out += Wy.astype("<f4").tobytes() + by.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-gru inference: ./infer weights.bin in.rec N
 * Input record: 16 raw bytes. Output record: 1 byte (class index 0..64). */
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }

    // Expected weight size
    long expected = 20 +
        256L * E * 4 +
        3L * (E * H + H * H + H) * 4 +
        (H * C + C) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    float *p = (float *)(wb + 20);
    float *Emb = p; p += 256 * E;
    float *Wz = p; p += E * H;
    float *Uz = p; p += H * H;
    float *bz = p; p += H;
    float *Wr = p; p += E * H;
    float *Ur = p; p += H * H;
    float *br = p; p += H;
    float *Wh = p; p += E * H;
    float *Uh = p; p += H * H;
    float *bh = p; p += H;
    float *Wy = p; p += H * C;
    float *by = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(H * sizeof(float));
    float *h_new = malloc(H * sizeof(float));
    float *x_emb = malloc(E * sizeof(float));
    float *z = malloc(H * sizeof(float));
    float *r = malloc(H * sizeof(float));
    float *h_tilde = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Initialize hidden state
        memset(h, 0, H * sizeof(float));

        for (int step = 0; step < d; step++) {
            // Embedding lookup
            const float *emb_row = Emb + xi[step] * E;
            memcpy(x_emb, emb_row, E * sizeof(float));

            // Update gate: z = sigmoid(x_emb @ Wz + h @ Uz + bz)
            for (int j = 0; j < H; j++) {
                float sum = bz[j];
                for (int e = 0; e < E; e++) sum += x_emb[e] * Wz[e * H + j];
                for (int hh = 0; hh < H; hh++) sum += h[hh] * Uz[hh * H + j];
                z[j] = sigmoid(sum);
            }

            // Reset gate: r = sigmoid(x_emb @ Wr + h @ Ur + br)
            for (int j = 0; j < H; j++) {
                float sum = br[j];
                for (int e = 0; e < E; e++) sum += x_emb[e] * Wr[e * H + j];
                for (int hh = 0; hh < H; hh++) sum += h[hh] * Ur[hh * H + j];
                r[j] = sigmoid(sum);
            }

            // Candidate hidden: h_tilde = tanh(x_emb @ Wh + (r * h) @ Uh + bh)
            for (int j = 0; j < H; j++) {
                float sum = bh[j];
                for (int e = 0; e < E; e++) sum += x_emb[e] * Wh[e * H + j];
                for (int hh = 0; hh < H; hh++) sum += r[hh] * h[hh] * Uh[hh * H + j];
                h_tilde[j] = tanh_f(sum);
            }

            // New hidden: h = (1 - z) * h + z * h_tilde
            for (int j = 0; j < H; j++) {
                h_new[j] = (1.0f - z[j]) * h[j] + z[j] * h_tilde[j];
            }
            memcpy(h, h_new, H * sizeof(float));
        }

        // Output logits: h @ Wy + by
        for (int c = 0; c < C; c++) {
            float sum = by[c];
            for (int j = 0; j < H; j++) sum += h[j] * Wy[j * C + c];
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;

        put_rec(stdout, &best, 1);
    }

    return 0;
}
```