```hypothesis
Family: label-gru (GRU with learned embeddings). The 16-byte context benefits from sequential modeling; GRU gating captures longer dependencies better than n-grams or fixed-window MLPs. Embeddings share statistical strength across 256 byte values. If dev accuracy ≤ 0.5157, it shows the context is too short or data too small for recurrent models to beat a well-tuned Kneser-Ney baseline.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters (chosen on tuning split, then trained on all train)
SEED = 1
EMBED_DIM = 32
HIDDEN_DIM = 128
LR = 1e-3
L2 = 1e-5
BATCH = 64
EPOCHS = 30
CLIP_GRAD = 1.0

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

    # Deterministic RNG
    rng = np.random.default_rng(SEED)

    # Initialize parameters
    E = EMBED_DIM
    H = HIDDEN_DIM
    # Embedding: 256 x E
    emb = (rng.normal(0, 0.01, (256, E))).astype(np.float32)
    # GRU weights: W (E, 3H), U (H, 3H), b (3H)
    W = (rng.normal(0, np.sqrt(2.0 / (E + 3*H)), (E, 3*H))).astype(np.float32)
    U = (rng.normal(0, np.sqrt(2.0 / (H + 3*H)), (H, 3*H))).astype(np.float32)
    b = np.zeros(3*H, dtype=np.float32)
    # Output layer
    W_out = (rng.normal(0, np.sqrt(2.0 / (H + C)), (H, C))).astype(np.float32)
    b_out = np.zeros(C, dtype=np.float32)

    params = [emb, W, U, b, W_out, b_out]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x_batch = X[idx]          # (B, 16)
            y_batch = y[idx]          # (B,)
            B = x_batch.shape[0]

            # Forward pass storage
            h = np.zeros((B, H), dtype=np.float32)
            xs = np.zeros((B, d, E), dtype=np.float32)
            hs = np.zeros((B, d+1, H), dtype=np.float32)  # hs[:,0] = 0
            zs = np.zeros((B, d, H), dtype=np.float32)
            rs = np.zeros((B, d, H), dtype=np.float32)
            h_tildes = np.zeros((B, d, H), dtype=np.float32)
            pre_z = np.zeros((B, d, H), dtype=np.float32)
            pre_r = np.zeros((B, d, H), dtype=np.float32)
            pre_h = np.zeros((B, d, H), dtype=np.float32)

            # Embedding lookup
            for j in range(d):
                xs[:, j, :] = emb[x_batch[:, j]]

            # GRU forward
            for step in range(d):
                x = xs[:, step, :]          # (B, E)
                h_prev = hs[:, step, :]     # (B, H)

                # Compute gates
                a = x @ W + h_prev @ U + b  # (B, 3H)
                pre_z[:, step, :] = a[:, :H]
                pre_r[:, step, :] = a[:, H:2*H]
                pre_h[:, step, :] = a[:, 2*H:]

                z = sigmoid(pre_z[:, step, :])
                r = sigmoid(pre_r[:, step, :])
                h_tilde = np.tanh(pre_h[:, step, :])

                h_new = (1 - z) * h_prev + z * h_tilde

                zs[:, step, :] = z
                rs[:, step, :] = r
                h_tildes[:, step, :] = h_tilde
                hs[:, step+1, :] = h_new

            h_final = hs[:, d, :]           # (B, H)
            scores = h_final @ W_out + b_out  # (B, C)
            probs = softmax(scores)

            # Loss and gradient on scores
            loss = -np.log(probs[np.arange(B), y_batch] + 1e-12).mean()
            dscores = probs
            dscores[np.arange(B), y_batch] -= 1.0
            dscores /= B

            # Backprop output layer
            dW_out = h_final.T @ dscores
            db_out = dscores.sum(axis=0)
            dh = dscores @ W_out.T  # (B, H)

            # Initialize parameter gradients
            demb = np.zeros_like(emb)
            dW = np.zeros_like(W)
            dU = np.zeros_like(U)
            db = np.zeros_like(b)

            # Backprop through time
            dh_next = dh
            for step in reversed(range(d)):
                h_prev = hs[:, step, :]
                z = zs[:, step, :]
                r = rs[:, step, :]
                h_tilde = h_tildes[:, step, :]
                x = xs[:, step, :]

                # Gradients for h_new = (1-z)*h_prev + z*h_tilde
                dz = dh_next * (h_tilde - h_prev)
                dh_tilde = dh_next * z
                dh_prev = dh_next * (1 - z)

                # Activation derivatives
                dz *= z * (1 - z)          # sigmoid'
                dr = np.zeros_like(r)
                dh_tilde *= (1 - h_tilde**2)  # tanh'

                # dr comes from h_tilde: h_tilde = tanh(W_h x + U_h (r * h_prev) + b_h)
                # So gradient w.r.t r: dh_tilde * (U_h @ (h_prev))? Actually we need to backprop through the pre_h.
                # pre_h = x @ W_h + (r * h_prev) @ U_h + b_h
                # Let's compute gradients for the combined pre-activations.

                # We have three gate pre-activations: pre_z, pre_r, pre_h.
                # Their gradients:
                dpre_z = dz
                dpre_h = dh_tilde
                # For r: pre_r -> r = sigmoid(pre_r). But r also used in pre_h as (r * h_prev).
                # So we need gradient from pre_h w.r.t r: dpre_h @ U_h^T * h_prev (elementwise).
                # U_h is the third block of U (H x H). U shape (H, 3H), so U_h = U[:, 2*H:]
                U_h = U[:, 2*H:]
                # dr contribution from pre_h: (dpre_h @ U_h.T) * h_prev
                dr += (dpre_h @ U_h.T) * h_prev
                # Now dr also goes through sigmoid:
                dr *= r * (1 - r)
                dpre_r = dr

                # Now accumulate gradients for W, U, b
                # dW = x.T @ [dpre_z, dpre_r, dpre_h]
                dW += x.T @ np.concatenate([dpre_z, dpre_r, dpre_h], axis=1)
                # dU = h_prev.T @ [dpre_z, dpre_r, dpre_h]
                dU += h_prev.T @ np.concatenate([dpre_z, dpre_r, dpre_h], axis=1)
                # db = sum of [dpre_z, dpre_r, dpre_h] over batch
                db += np.concatenate([dpre_z, dpre_r, dpre_h], axis=1).sum(axis=0)

                # Embedding gradient for this step
                # dpre/dx = W, so dx = [dpre_z, dpre_r, dpre_h] @ W^T
                dx = np.concatenate([dpre_z, dpre_r, dpre_h], axis=1) @ W.T
                # Accumulate to demb for the indices used at this step
                for j in range(B):
                    demb[x_batch[idx[j], step]] += dx[j]

                # dh_prev also gets contributions from pre_z, pre_r, pre_h via U_z, U_r, U_h
                # pre_z = x @ W_z + h_prev @ U_z + b_z -> gradient w.r.t h_prev: dpre_z @ U_z^T
                U_z = U[:, :H]
                U_r = U[:, H:2*H]
                dh_prev += dpre_z @ U_z.T + dpre_r @ U_r.T
                # For pre_h: pre_h = x @ W_h + (r * h_prev) @ U_h + b_h
                # gradient w.r.t h_prev: (dpre_h @ U_h.T) * r
                dh_prev += (dpre_h @ U_h.T) * r

                dh_next = dh_prev

            # Add L2 regularization gradients
            dW += L2 * W
            dU += L2 * U
            dW_out += L2 * W_out
            # Note: we don't regularize embeddings and biases typically.

            # Gradient clipping
            grads = [demb, dW, dU, db, dW_out, db_out]
            total_norm = np.sqrt(sum(np.sum(g**2) for g in grads))
            if total_norm > CLIP_GRAD:
                factor = CLIP_GRAD / (total_norm + 1e-12)
                grads = [g * factor for g in grads]

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * (g * g)
                m_hat = m[i] / (1 - 0.9**t)
                v_hat = v[i] / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # After training, write weights.bin
    # Header: magic, d, E, H, C
    magic = 0x47525531  # "GRU1"
    header = struct.pack("<5i", magic, d, E, H, C)
    # Matrices in order: emb (256,E), W (E,3H), U (H,3H), b (3H), W_out (H,C), b_out (C)
    body = (emb.astype("<f4").tobytes() +
            W.astype("<f4").tobytes() +
            U.astype("<f4").tobytes() +
            b.astype("<f4").tobytes() +
            W_out.astype("<f4").tobytes() +
            b_out.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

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

static inline float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad weights dims\n"); return 3; }

    long expected_floats = 256L * E + E * 3L * H + H * 3L * H + 3L * H + H * C + C;
    if (nw != 20 + 4 * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *emb = p; p += 256 * E;
    const float *W = p; p += E * 3 * H;
    const float *U = p; p += H * 3 * H;
    const float *b = p; p += 3 * H;
    const float *W_out = p; p += H * C;
    const float *b_out = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *h_new = malloc(H * sizeof(float));
    float *x_emb = malloc(E * sizeof(float));
    float *pre = malloc(3 * H * sizeof(float));
    float *z = malloc(H * sizeof(float));
    float *r = malloc(H * sizeof(float));
    float *h_tilde = malloc(H * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            // embedding lookup
            const float *e = emb + xi[step] * E;
            memcpy(x_emb, e, E * sizeof(float));

            // pre = x_emb @ W + h @ U + b
            for (int j = 0; j < 3 * H; j++) {
                float sum = b[j];
                for (int ii = 0; ii < E; ii++) sum += x_emb[ii] * W[ii * 3 * H + j];
                for (int ii = 0; ii < H; ii++) sum += h[ii] * U[ii * 3 * H + j];
                pre[j] = sum;
            }

            // gates
            for (int j = 0; j < H; j++) {
                z[j] = sigmoid(pre[j]);
                r[j] = sigmoid(pre[H + j]);
                h_tilde[j] = tanhf(pre[2 * H + j]);
                h_new[j] = (1.0f - z[j]) * h[j] + z[j] * h_tilde[j];
            }
            memcpy(h, h_new, H * sizeof(float));
        }

        // output scores
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int j = 0; j < H; j++) sum += h[j] * W_out[j * C + c];
            scores[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```