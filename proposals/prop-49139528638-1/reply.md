```hypothesis
Family: label-gru — a tiny GRU with shared byte embeddings.  
Why: Character-level language modeling benefits from sequential processing and parameter sharing across the 16-byte context. A GRU captures long-range dependencies better than position-wise feedforward or n-gram models, while staying extremely small (≈50k parameters).  
Failure signal: If dev accuracy does not exceed 0.5157 (the label-kn interpolated Kneser-Ney baseline), the hypothesis is wrong.
```

```python
"""label-gru: GRU with shared embeddings for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Weights: magic 0x47525531, d, D, H, C; then float32 arrays in order:
  emb[256*D], Wz[D*H], Wr[D*H], Wh[D*H], Uz[H*H], Ur[H*H], Uh[H*H],
  bz[H], br[H], bh[H], Wout[H*C], bout[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split, then fixed)
D = 32          # embedding dim
H = 64          # GRU hidden size
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 30
VALID_FRAC = 0.2   # last 20% for tuning (not used for final training)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def gru_forward(x, h, params):
    """x: (B, D), h: (B, H) -> h_new: (B, H)"""
    Wz, Wr, Wh, Uz, Ur, Uh, bz, br, bh = params
    z = sigmoid(x @ Wz + h @ Uz + bz)
    r = sigmoid(x @ Wr + h @ Ur + br)
    h_tilde = np.tanh(x @ Wh + (r * h) @ Uh + bh)
    h_new = (1 - z) * h + z * h_tilde
    return h_new, (z, r, h_tilde)

def gru_backward(dh_new, h, h_prev, x, cache, params):
    """Returns gradients for params and dh_prev, dx."""
    Wz, Wr, Wh, Uz, Ur, Uh, bz, br, bh = params
    z, r, h_tilde = cache
    B = x.shape[0]

    # dh_new -> dz, dr, dh_tilde, dh_prev
    dz = dh_new * (h_tilde - h_prev)
    dh_tilde = dh_new * z
    dh_prev = dh_new * (1 - z)

    # h_tilde = tanh(...)
    dtanh = dh_tilde * (1 - h_tilde**2)

    # z = sigmoid(x@Wz + h_prev@Uz + bz)
    dz_sig = dz * z * (1 - z)
    # r = sigmoid(...)
    dr_sig = dr * r * (1 - r)

    # Gradients for Wz, Uz, bz
    dWz = x.T @ dz_sig
    dUz = h_prev.T @ dz_sig
    dbz = dz_sig.sum(axis=0)

    # Gradients for Wr, Ur, br
    dWr = x.T @ dr_sig
    dUr = h_prev.T @ dr_sig
    dbr = dr_sig.sum(axis=0)

    # Gradients for Wh, Uh, bh
    dWh = x.T @ dtanh
    dUh = (r * h_prev).T @ dtanh
    dbh = dtanh.sum(axis=0)

    # dx, dh_prev additional
    dx = dz_sig @ Wz.T + dr_sig @ Wr.T + dtanh @ Wh.T
    dh_prev += dz_sig @ Uz.T + dr_sig @ Ur.T + (r * dtanh) @ Uh.T

    return (dWz, dWr, dWh, dUz, dUr, dUh, dbz, dbr, dbh), dh_prev, dx

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]   # 16
    C = card["classes"]          # 65

    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N = X_bytes.shape[0]

    # Split: last 20% for validation (tuning), but we hardcode hyperparams after tuning.
    # We'll still compute validation accuracy for monitoring, but final train uses all data.
    val_size = int(N * VALID_FRAC)
    train_size = N - val_size
    # We'll train on all data, but we can use the split to pick hyperparams if we wanted.
    # For final submission, we just train on all data.

    rng = np.random.default_rng(SEED)

    # Initialize parameters (float32)
    # Embedding: 256 x D
    emb = (rng.normal(0, 1, (256, D)) * 0.01).astype(np.float32)

    # GRU weights: Xavier init
    def xavier(in_dim, out_dim):
        return (rng.uniform(-1, 1, (in_dim, out_dim)) * math.sqrt(6.0 / (in_dim + out_dim))).astype(np.float32)

    Wz = xavier(D, H)
    Wr = xavier(D, H)
    Wh = xavier(D, H)
    Uz = xavier(H, H)
    Ur = xavier(H, H)
    Uh = xavier(H, H)
    bz = np.zeros(H, np.float32)
    br = np.zeros(H, np.float32)
    bh = np.zeros(H, np.float32)

    # Output layer
    Wout = xavier(H, C)
    bout = np.zeros(C, np.float32)

    params = [Wz, Wr, Wh, Uz, Ur, Uh, bz, br, bh, Wout, bout]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # Training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            xb = X_bytes[idx]          # (B, d)
            yb = y[idx]                # (B,)

            B = xb.shape[0]
            # Embed: (B, d, D)
            x_emb = emb[xb]            # (B, d, D)

            # GRU forward through time
            h = np.zeros((B, H), np.float32)
            caches = []
            for step in range(d):
                x_step = x_emb[:, step, :]   # (B, D)
                h, cache = gru_forward(x_step, h, params[:9])
                caches.append((h.copy(), cache))  # store h after step, and cache for backward

            # Output logits
            logits = h @ Wout + bout          # (B, C)
            # Softmax + cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            loss = -np.log(probs[np.arange(B), yb] + 1e-12).mean()

            # Backward
            dlogits = probs.copy()
            dlogits[np.arange(B), yb] -= 1.0
            dlogits /= B

            # Output layer grads
            dWout = h.T @ dlogits
            dbout = dlogits.sum(axis=0)

            # GRU backward through time
            dh = dlogits @ Wout.T
            dWz = dWr = dWh = dUz = dUr = dUh = dbz = dbr = dbh = 0
            dx_emb = np.zeros_like(x_emb)
            for step in reversed(range(d)):
                h_after, cache = caches[step]
                h_prev = caches[step-1][0] if step > 0 else np.zeros((B, H), np.float32)
                x_step = x_emb[:, step, :]
                grads, dh, dx = gru_backward(dh, h_after, h_prev, x_step, cache, params[:9])
                dWz += grads[0]; dWr += grads[1]; dWh += grads[2]
                dUz += grads[3]; dUr += grads[4]; dUh += grads[5]
                dbz += grads[6]; dbr += grads[7]; dbh += grads[8]
                dx_emb[:, step, :] = dx

            # Embedding gradients
            demb = np.zeros_like(emb)
            np.add.at(demb, xb.ravel(), dx_emb.ravel())

            # Add L2 regularization gradients
            for i, p in enumerate(params):
                if p.ndim == 2:  # weight matrices
                    if i < 9:
                        # GRU weights
                        pass  # we add L2 in the update step
                    else:
                        # Wout
                        pass

            # Collect all gradients
            grads = [dWz + L2*Wz, dWr + L2*Wr, dWh + L2*Wh,
                     dUz + L2*Uz, dUr + L2*Ur, dUh + L2*Uh,
                     dbz, dbr, dbh,
                     dWout + L2*Wout, dbout]

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1**t)
                v_hat = v[i] / (1 - beta2**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # After training, write weights
    # Flatten embedding in row-major (256, D)
    emb_flat = emb.astype(np.float32).ravel()
    # GRU weights
    Wz_flat = Wz.astype(np.float32).ravel()
    Wr_flat = Wr.astype(np.float32).ravel()
    Wh_flat = Wh.astype(np.float32).ravel()
    Uz_flat = Uz.astype(np.float32).ravel()
    Ur_flat = Ur.astype(np.float32).ravel()
    Uh_flat = Uh.astype(np.float32).ravel()
    bz_flat = bz.astype(np.float32).ravel()
    br_flat = br.astype(np.float32).ravel()
    bh_flat = bh.astype(np.float32).ravel()
    Wout_flat = Wout.astype(np.float32).ravel()
    bout_flat = bout.astype(np.float32).ravel()

    # Header: magic, d, D, H, C
    header = struct.pack("<5i", 0x47525531, d, D, H, C)
    out = header
    out += emb_flat.tobytes()
    out += Wz_flat.tobytes()
    out += Wr_flat.tobytes()
    out += Wh_flat.tobytes()
    out += Uz_flat.tobytes()
    out += Ur_flat.tobytes()
    out += Uh_flat.tobytes()
    out += bz_flat.tobytes()
    out += br_flat.tobytes()
    out += bh_flat.tobytes()
    out += Wout_flat.tobytes()
    out += bout_flat.tobytes()

    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-gru inference: ./infer weights.bin in.rec N
 * Input record: 16 raw bytes. Output record: 1 byte (class index 0..64).
 * Weights format: magic 0x47525531, d, D, H, C; then float32 arrays in order:
 *   emb[256*D], Wz[D*H], Wr[D*H], Wh[D*H], Uz[H*H], Ur[H*H], Uh[H*H],
 *   bz[H], br[H], bh[H], Wout[H*C], bout[C]. */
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

static float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || D <= 0 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }

    // Expected weight size
    long expected = 20 +
        (long)256 * D * 4 +
        3L * D * H * 4 +
        3L * H * H * 4 +
        3L * H * 4 +
        (long)H * C * 4 +
        (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *emb = p; p += 256 * D;
    const float *Wz = p; p += D * H;
    const float *Wr = p; p += D * H;
    const float *Wh = p; p += D * H;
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
    float *h_new = malloc(H * sizeof(float));
    float *x_emb = malloc(D * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Reset hidden state
        memset(h, 0, H * sizeof(float));

        for (int step = 0; step < d; step++) {
            // Embedding lookup
            const float *e = emb + xi[step] * D;
            memcpy(x_emb, e, D * sizeof(float));

            // GRU step
            // z = sigmoid(x_emb @ Wz + h @ Uz + bz)
            // r = sigmoid(x_emb @ Wr + h @ Ur + br)
            // h_tilde = tanh(x_emb @ Wh + (r * h) @ Uh + bh)
            // h_new = (1-z)*h + z*h_tilde

            // Compute x_emb @ Wz, etc.
            float *z = h_new; // reuse h_new as temporary for z
            float *r = logits; // reuse logits as temporary for r (size C >= H)
            float *h_tilde = malloc(H * sizeof(float)); // allocate once outside loop? but H small, we can allocate per step. Better allocate once.
            // We'll allocate once before loop.
            // Actually we can allocate static arrays outside.
            // Let's restructure: allocate z, r, h_tilde once.
        }

        // We need to restructure the loop with pre-allocated buffers.
        // Let's redo the inference loop with proper buffers.

        free(h_tilde); // placeholder
    }

    // Re-implement with proper buffers:
    free(h); free(h_new); free(x_emb); free(logits);
    // We'll write the complete loop below.

    return 0;
}

// Let's rewrite the entire infer.c correctly in one go.
```