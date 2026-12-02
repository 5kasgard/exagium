```hypothesis
A small GRU with byte embeddings processes the 16-byte context sequentially, capturing longer-range dependencies than n-gram models. The recurrent structure allows flexible context mixing, which should outperform Kneser-Ney on this character prediction task. If dev accuracy does not exceed 0.5157, it indicates the training data is too limited for neural sequence models to beat smoothed n-grams.
```

```python
"""GRU family for next-character prediction: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Architecture: byte embedding (256 x D), GRU (D=H=64), linear output (H x 65).
Adam lr=1e-3, L2=1e-4, batch=64, epochs=30. Weights exported as flat float32 array."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
H = 64          # hidden size = embedding dim
SEED = 1
LR = 1e-3
L2 = 1e-4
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

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]  # 16
    N = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Parameters (float32)
    E  = rng.uniform(-0.1, 0.1, (256, H)).astype(np.float32)
    Wz = rng.uniform(-0.1, 0.1, (H, H)).astype(np.float32)
    Uz = rng.uniform(-0.1, 0.1, (H, H)).astype(np.float32)
    bz = np.zeros(H, np.float32)
    Wr = rng.uniform(-0.1, 0.1, (H, H)).astype(np.float32)
    Ur = rng.uniform(-0.1, 0.1, (H, H)).astype(np.float32)
    br = np.zeros(H, np.float32)
    Wh = rng.uniform(-0.1, 0.1, (H, H)).astype(np.float32)
    Uh = rng.uniform(-0.1, 0.1, (H, H)).astype(np.float32)
    bh = np.zeros(H, np.float32)
    Wo = rng.uniform(-0.1, 0.1, (H, C)).astype(np.float32)
    bo = np.zeros(C, np.float32)

    params = [E, Wz, Uz, bz, Wr, Ur, br, Wh, Uh, bh, Wo, bo]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Precompute one-hot targets for loss
    # We'll compute loss per batch using indexing

    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]          # (B, 16)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward pass
            h = np.zeros((B, H), np.float32)
            caches = []
            for step in range(d):
                x_t = E[xb[:, step]]          # (B, H)
                z = sigmoid(x_t @ Wz + h @ Uz + bz)
                r = sigmoid(x_t @ Wr + h @ Ur + br)
                h_tilde = np.tanh(x_t @ Wh + (r * h) @ Uh + bh)
                h_new = (1 - z) * h + z * h_tilde
                caches.append((x_t, h.copy(), z, r, h_tilde, h_new))
                h = h_new

            # Output logits
            logits = h @ Wo + bo                # (B, C)
            # Softmax + cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            loss = -np.log(probs[np.arange(B), yb] + 1e-12).mean()

            # Backward pass
            dlogits = probs
            dlogits[np.arange(B), yb] -= 1.0
            dlogits /= B

            dWo = h.T @ dlogits
            dbo = dlogits.sum(axis=0)
            dh = dlogits @ Wo.T

            # Initialize parameter gradients
            grads = [np.zeros_like(p) for p in params]
            dE, dWz, dUz, dbz, dWr, dUr, dbr, dWh, dUh, dbh, dWo_, dbo_ = grads
            dWo_[:] = dWo
            dbo_[:] = dbo

            for step in reversed(range(d)):
                x_t, h_prev, z, r, h_tilde, h_cur = caches[step]

                dh_prev = (1 - z) * dh
                dz = (h_tilde - h_prev) * dh
                dh_tilde = z * dh

                # h_tilde = tanh( x_t @ Wh + (r * h_prev) @ Uh + bh )
                dtanh = (1 - h_tilde**2) * dh_tilde
                dWh += x_t.T @ dtanh
                dUh += (r * h_prev).T @ dtanh
                dbh += dtanh.sum(axis=0)
                dr = (dtanh @ Uh.T) * h_prev
                dh_prev += (dtanh @ Uh.T) * r

                # r = sigmoid(x_t @ Wr + h_prev @ Ur + br)
                dsig_r = r * (1 - r) * dr
                dWr += x_t.T @ dsig_r
                dUr += h_prev.T @ dsig_r
                dbr += dsig_r.sum(axis=0)
                dh_prev += dsig_r @ Ur.T

                # z = sigmoid(x_t @ Wz + h_prev @ Uz + bz)
                dsig_z = z * (1 - z) * dz
                dWz += x_t.T @ dsig_z
                dUz += h_prev.T @ dsig_z
                dbz += dsig_z.sum(axis=0)
                dh_prev += dsig_z @ Uz.T

                # Embedding gradient
                dx_t = dsig_z @ Wz.T + dsig_r @ Wr.T + dtanh @ Wh.T
                for i in range(B):
                    dE[xb[i, step]] += dx_t[i]

                dh = dh_prev

            # L2 regularization gradients
            for i, p in enumerate(params):
                grads[i] += L2 * p

            # Gradient clipping
            total_norm = 0.0
            for g in grads:
                total_norm += np.sum(g * g)
            total_norm = math.sqrt(total_norm)
            if total_norm > CLIP:
                scale = CLIP / total_norm
                for g in grads:
                    g *= scale

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, H, C, then flat float32 array
    # Order: E, Wz, Uz, bz, Wr, Ur, br, Wh, Uh, bh, Wo, bo
    flat = np.concatenate([p.ravel() for p in params]).astype(np.float32)
    header = struct.pack("<4i", 0x47525531, d, H, C)  # "GRU1"
    open(sys.argv[4], "wb").write(header + flat.tobytes())

if __name__ == "__main__":
    main()
```

```c
/* GRU inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index). */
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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x47525531) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 16 || C != 65 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16 + 4L * (256L * H + 3L * (H * H + H * H + H) + H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *E  = p; p += 256 * H;
    const float *Wz = p; p += H * H;
    const float *Uz = p; p += H * H;
    const float *bz = p; p += H;
    const float *Wr = p; p += H * H;
    const float *Ur = p; p += H * H;
    const float *br = p; p += H;
    const float *Wh = p; p += H * H;
    const float *Uh = p; p += H * H;
    const float *bh = p; p += H;
    const float *Wo = p; p += H * C;
    const float *bo = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *z = malloc(H * sizeof(float));
    float *r = malloc(H * sizeof(float));
    float *h_tilde = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *tmp = malloc(H * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            const float *x_t = E + xi[step] * H;

            // z = sigmoid(x_t @ Wz + h @ Uz + bz)
            for (int j = 0; j < H; j++) {
                float sum = bz[j];
                for (int k = 0; k < H; k++) sum += x_t[k] * Wz[k * H + j];
                for (int k = 0; k < H; k++) sum += h[k] * Uz[k * H + j];
                z[j] = sigmoid(sum);
            }
            // r = sigmoid(x_t @ Wr + h @ Ur + br)
            for (int j = 0; j < H; j++) {
                float sum = br[j];
                for (int k = 0; k < H; k++) sum += x_t[k] * Wr[k * H + j];
                for (int k = 0; k < H; k++) sum += h[k] * Ur[k * H + j];
                r[j] = sigmoid(sum);
            }
            // h_tilde = tanh(x_t @ Wh + (r * h) @ Uh + bh)
            for (int j = 0; j < H; j++) {
                float sum = bh[j];
                for (int k = 0; k < H; k++) sum += x_t[k] * Wh[k * H + j];
                for (int k = 0; k < H; k++) sum += r[k] * h[k] * Uh[k * H + j];
                h_tilde[j] = tanh_f(sum);
            }
            // h_new = (1 - z) * h + z * h_tilde
            for (int j = 0; j < H; j++) {
                h[j] = (1.0f - z[j]) * h[j] + z[j] * h_tilde[j];
            }
        }
        // logits = h @ Wo + bo
        for (int c = 0; c < C; c++) {
            float sum = bo[c];
            for (int j = 0; j < H; j++) sum += h[j] * Wo[j * C + c];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```