```hypothesis
We propose a "label-gru" family: a single-layer GRU with byte embeddings that processes the 16-byte context sequentially. Character-level language modeling benefits from recurrent processing to capture variable-order dependencies; GRUs are parameter-efficient and fast at inference. If dev accuracy does not exceed 0.5157 (the Kneser-Ney baseline) or inference cost per item is not lower, the model does not meet the goal.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split, then fixed)
E = 32          # embedding dimension
H = 64          # GRU hidden size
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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]  # 16

    rng = np.random.default_rng(SEED)
    n = X.shape[0]

    # Initialize weights (float32)
    # Embedding: 256 x E
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / (256 + E))).astype(np.float32)
    # GRU weights
    def init_pair(in_dim, out_dim):
        W = (rng.uniform(-1, 1, (in_dim, out_dim)) * math.sqrt(6.0 / (in_dim + out_dim))).astype(np.float32)
        U = (rng.uniform(-1, 1, (out_dim, out_dim)) * math.sqrt(6.0 / (2 * out_dim))).astype(np.float32)
        b = np.zeros(out_dim, np.float32)
        return W, U, b
    Wz, Uz, bz = init_pair(E, H)
    Wr, Ur, br = init_pair(E, H)
    Wh, Uh, bh = init_pair(E, H)
    # Output layer
    Wout = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / (H + C))).astype(np.float32)
    bout = np.zeros(C, np.float32)

    params = [emb, Wz, Uz, bz, Wr, Ur, br, Wh, Uh, bh, Wout, bout]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward pass
            # Embedding lookup
            x_emb = emb[xb]      # (B, d, E)
            h = np.zeros((B, H), np.float32)
            # Store intermediates for backward
            zs, rs, h_tildes, hs = [], [], [], []
            for step in range(d):
                x = x_emb[:, step, :]          # (B, E)
                z = sigmoid(x @ Wz + h @ Uz + bz)
                r = sigmoid(x @ Wr + h @ Ur + br)
                h_tilde = np.tanh(x @ Wh + (r * h) @ Uh + bh)
                h = (1 - z) * h + z * h_tilde
                zs.append(z); rs.append(r); h_tildes.append(h_tilde); hs.append(h)
            # Output
            logits = h @ Wout + bout           # (B, C)
            probs = softmax(logits)
            # Loss gradient
            dlogits = probs
            dlogits[np.arange(B), yb] -= 1.0
            dlogits /= B

            # Backward pass
            dWout = hs[-1].T @ dlogits
            dbout = dlogits.sum(axis=0)
            dh = dlogits @ Wout.T              # (B, H)

            # Gradients for GRU parameters
            dWz = dUz = dbz = 0
            dWr = dUr = dbr = 0
            dWh = dUh = dbh = 0
            # dE will be accumulated per byte
            dE = np.zeros_like(emb)

            for step in reversed(range(d)):
                z = zs[step]; r = rs[step]; h_tilde = h_tildes[step]
                h_prev = hs[step-1] if step > 0 else np.zeros((B, H), np.float32)
                x = x_emb[:, step, :]

                # dh_next = dh
                dz = dh * (h_tilde - h_prev)
                dh_tilde = dh * z
                dh_prev = dh * (1 - z)

                # h_tilde = tanh(x Wh + (r * h_prev) Uh + bh)
                dtanh = dh_tilde * (1 - h_tilde**2)
                dWh += x.T @ dtanh
                dUh += (r * h_prev).T @ dtanh
                dbh += dtanh.sum(axis=0)
                d_rh_prev = dtanh @ Uh.T
                dr = d_rh_prev * h_prev
                dh_prev += d_rh_prev * r

                # z = sigmoid(...)
                dsig_z = dz * z * (1 - z)
                dWz += x.T @ dsig_z
                dUz += h_prev.T @ dsig_z
                dbz += dsig_z.sum(axis=0)

                # r = sigmoid(...)
                dsig_r = dr * r * (1 - r)
                dWr += x.T @ dsig_r
                dUr += h_prev.T @ dsig_r
                dbr += dsig_r.sum(axis=0)

                # dx from all gates
                dx = dsig_z @ Wz.T + dsig_r @ Wr.T + dtanh @ Wh.T
                # Accumulate embedding gradients
                np.add.at(dE, xb[:, step], dx)

                dh = dh_prev

            # Add L2 regularization gradients
            for p, dp in zip(params, [dE, dWz, dUz, dbz, dWr, dUr, dbr, dWh, dUh, dbh, dWout, dbout]):
                if p is not emb and p is not Wout and p is not bout:  # no L2 on embedding and output bias? We'll apply to all weights.
                    pass
            # We'll apply L2 to all weights (not biases) for simplicity
            dWz += L2 * Wz; dUz += L2 * Uz
            dWr += L2 * Wr; dUr += L2 * Ur
            dWh += L2 * Wh; dUh += L2 * Uh
            dWout += L2 * Wout
            # No L2 on biases and embedding

            # Gradient clipping
            grads = [dE, dWz, dUz, dbz, dWr, dUr, dbr, dWh, dUh, dbh, dWout, dbout]
            norm = math.sqrt(sum((g**2).sum() for g in grads))
            if norm > CLIP:
                scale = CLIP / norm
                grads = [g * scale for g in grads]

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9**t)
                v_hat = v[i] / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # After training, write weights
    # Format: magic, d, E, H, C, then all arrays in order
    magic = 0x47525531  # GRU1
    out = struct.pack("<4i", magic, d, E, H, C)
    out += emb.astype("<f4").tobytes()
    out += Wz.astype("<f4").tobytes()
    out += Uz.astype("<f4").tobytes()
    out += bz.astype("<f4").tobytes()
    out += Wr.astype("<f4").tobytes()
    out += Ur.astype("<f4").tobytes()
    out += br.astype("<f4").tobytes()
    out += Wh.astype("<f4").tobytes()
    out += Uh.astype("<f4").tobytes()
    out += bh.astype("<f4").tobytes()
    out += Wout.astype("<f4").tobytes()
    out += bout.astype("<f4").tobytes()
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || E != 32 || H != 64 || C != 65) { fprintf(stderr, "unexpected dimensions\n"); return 3; }

    // Expected weight size
    long expected = 20 +
        256 * E * 4 +
        6 * E * H * 4 +   // Wz, Uz, Wr, Ur, Wh, Uh
        3 * H * 4 +       // bz, br, bh
        H * C * 4 +       // Wout
        C * 4;            // bout
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *emb = p; p += 256 * E;
    const float *Wz = p; p += E * H;
    const float *Uz = p; p += H * H;
    const float *bz = p; p += H;
    const float *Wr = p; p += E * H;
    const float *Ur = p; p += H * H;
    const float *br = p; p += H;
    const float *Wh = p; p += E * H;
    const float *Uh = p; p += H * H;
    const float *bh = p; p += H;
    const float *Wout = p; p += H * C;
    const float *bout = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Temporary arrays
    float h[H], h_prev[H];
    float z[H], r[H], h_tilde[H];
    float logits[C];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Initialize hidden state to zero
        memset(h, 0, H * sizeof(float));

        for (int step = 0; step < d; step++) {
            // Embedding lookup
            const float *x_emb = emb + xi[step] * E;

            // Compute z = sigmoid(x*Wz + h*Uz + bz)
            for (int j = 0; j < H; j++) {
                float sum = bz[j];
                for (int e = 0; e < E; e++) sum += x_emb[e] * Wz[e * H + j];
                for (int u = 0; u < H; u++) sum += h[u] * Uz[u * H + j];
                z[j] = 1.0f / (1.0f + expf(-sum));
            }
            // Compute r = sigmoid(x*Wr + h*Ur + br)
            for (int j = 0; j < H; j++) {
                float sum = br[j];
                for (int e = 0; e < E; e++) sum += x_emb[e] * Wr[e * H + j];
                for (int u = 0; u < H; u++) sum += h[u] * Ur[u * H + j];
                r[j] = 1.0f / (1.0f + expf(-sum));
            }
            // Compute h_tilde = tanh(x*Wh + (r*h)*Uh + bh)
            for (int j = 0; j < H; j++) {
                float sum = bh[j];
                for (int e = 0; e < E; e++) sum += x_emb[e] * Wh[e * H + j];
                for (int u = 0; u < H; u++) sum += r[u] * h[u] * Uh[u * H + j];
                h_tilde[j] = tanhf(sum);
            }
            // Update h
            for (int j = 0; j < H; j++) {
                h[j] = (1.0f - z[j]) * h[j] + z[j] * h_tilde[j];
            }
        }

        // Output layer
        for (int c = 0; c < C; c++) {
            float sum = bout[c];
            for (int u = 0; u < H; u++) sum += h[u] * Wout[u * C + c];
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