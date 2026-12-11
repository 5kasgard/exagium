```hypothesis
Family: label-gru (character-level GRU with 32-dim embeddings, 64 hidden units).
Why: The 16-byte context benefits from sequential processing; GRU captures variable-length dependencies better than fixed n-grams or shallow MLPs, and the tiny size keeps inference fast.
Failure signal: If dev accuracy ≤ 0.5157 (label-kn) or Ir/item > 50000, the family does not meet the goal.
```

```python
"""label-gru: character-level GRU for next-byte prediction.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, stdlib+numpy only.
Weights format (little-endian):
  magic(0x47525531), E, H, C, L (int32 each)
  embeddings[256*E], W[E*3H], U[H*3H], b[3H], V[H*C], c[C] (float32 each)
"""
import json, math, struct, sys
import numpy as np

# Hyperparameters (chosen on tuning split)
E = 32          # embedding dim
H = 64          # GRU hidden size
BATCH = 64
LR = 1e-3
EPOCHS = 10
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
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize weights
    embed = (rng.normal(0, 0.01, (256, E))).astype(np.float32)
    # GRU: [W_z, W_r, W_h] each (E, H) -> concat (E, 3H)
    W = (rng.normal(0, math.sqrt(2.0 / E), (E, 3 * H))).astype(np.float32)
    U = (rng.normal(0, math.sqrt(2.0 / H), (H, 3 * H))).astype(np.float32)
    b = np.zeros(3 * H, dtype=np.float32)
    V = (rng.normal(0, math.sqrt(2.0 / H), (H, C))).astype(np.float32)
    c = np.zeros(C, dtype=np.float32)

    # Adam state
    params = [embed, W, U, b, V, c]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # Training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, 16)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward pass: store intermediates for BPTT
            h = np.zeros((B, H), dtype=np.float32)
            hs = []              # h at each step (including initial 0)
            hs.append(h.copy())
            xs_emb = []          # embedded inputs
            gates = []           # (z, r, h_tilde) before nonlinearity
            for step in range(d):
                x_emb = embed[xb[:, step]]          # (B, E)
                xs_emb.append(x_emb)
                # GRU step
                wx = x_emb @ W                      # (B, 3H)
                uh = h @ U                          # (B, 3H)
                g = wx + uh + b                     # (B, 3H)
                z = sigmoid(g[:, :H])
                r = sigmoid(g[:, H:2*H])
                h_tilde = np.tanh(g[:, 2*H:])
                h = (1 - z) * h + z * h_tilde
                hs.append(h.copy())
                gates.append((z.copy(), r.copy(), h_tilde.copy()))

            # Output layer
            logits = h @ V + c                      # (B, C)
            # Softmax + cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            loss = -np.log(probs[np.arange(B), yb] + 1e-12).mean()

            # Backward pass
            dlogits = probs.copy()
            dlogits[np.arange(B), yb] -= 1.0
            dlogits /= B

            dV = hs[-1].T @ dlogits                 # (H, C)
            dc = dlogits.sum(axis=0)                # (C,)
            dh_next = dlogits @ V.T                 # (B, H)

            # Gradients for GRU params
            dW = np.zeros_like(W)
            dU = np.zeros_like(U)
            db = np.zeros_like(b)
            dembed = np.zeros_like(embed)

            # BPTT
            for step in reversed(range(d)):
                h_prev = hs[step]
                h_cur = hs[step + 1]
                z, r, h_tilde = gates[step]
                x_emb = xs_emb[step]

                # dh_cur comes from dh_next and from next step's recurrence
                dh = dh_next.copy()

                # dh_tilde = dh * z
                dh_tilde = dh * z
                # dz = dh * (h_tilde - h_prev)
                dz = dh * (h_tilde - h_prev)
                # dr = dh * 0 (no direct path, but through h_tilde)
                # Actually h_tilde = tanh(W_h x + U_h (r * h_prev) + b_h)
                # So we need derivative wrt r: dh_tilde * (1 - h_tilde^2) * (U_h * h_prev)
                # We'll compute combined gradient on g = [z, r, h_tilde] pre-nonlinearity
                dg = np.zeros((B, 3 * H), dtype=np.float32)
                dg[:, :H] = dz * z * (1 - z)                    # derivative of sigmoid
                dg[:, 2*H:] = dh_tilde * (1 - h_tilde * h_tilde) # derivative of tanh
                # For r: h_tilde depends on r via (r * h_prev) in U_h part
                # Let U_h be the last H columns of U, W_h last H columns of W
                U_h = U[:, 2*H:]
                W_h = W[:, 2*H:]
                # dh_tilde/d(r * h_prev) = (1 - h_tilde^2) * U_h
                # So d(r * h_prev) = dh_tilde * (1 - h_tilde^2) * U_h
                # Then dr = d(r * h_prev) * h_prev
                dr_intermediate = dg[:, 2*H:] @ U_h.T           # (B, H)
                dr = dr_intermediate * h_prev
                dg[:, H:2*H] = dr * r * (1 - r)                 # derivative of sigmoid

                # Now dg is gradient wrt g = wx + uh + b
                db += dg.sum(axis=0)
                dW += x_emb.T @ dg
                dU += h_prev.T @ dg
                dx_emb = dg @ W.T
                dh_prev = dg @ U.T
                # Add contribution from recurrence: dh also flows to h_prev via (1-z) and via r
                dh_prev += dh * (1 - z)
                dh_prev += dr_intermediate * r  # because r * h_prev, derivative wrt h_prev is r

                dembed[xb[:, step]] += dx_emb
                dh_next = dh_prev

            # Adam update
            grads = [dembed, dW, dU, db, dV, dc]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Save weights
    magic = 0x47525531  # 'GRU1'
    header = struct.pack("<5i", magic, E, H, C, d)
    # Order: embed, W, U, b, V, c
    body = (embed.astype("<f4").tobytes() +
            W.astype("<f4").tobytes() +
            U.astype("<f4").tobytes() +
            b.astype("<f4").tobytes() +
            V.astype("<f4").tobytes() +
            c.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-gru inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index 0..64). */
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

static inline float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x47525531) { fprintf(stderr, "bad magic\n"); return 3; }
    int E = hd[1], H = hd[2], C = hd[3], L = hd[4];
    if (L != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20L + 4L * (256L * E + 3L * E * H + 3L * H * H + 3L * H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *embed = p; p += 256 * E;
    const float *W = p; p += 3 * E * H;
    const float *U = p; p += 3 * H * H;
    const float *b = p; p += 3 * H;
    const float *V = p; p += H * C;
    const float *c = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *h_new = malloc(H * sizeof(float));
    float *g = malloc(3 * H * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    unsigned char best;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < 16; step++) {
            const float *x_emb = embed + xi[step] * E;
            // wx = x_emb @ W
            for (int j = 0; j < 3 * H; j++) {
                float sum = b[j];
                for (int e = 0; e < E; e++) sum += x_emb[e] * W[e * (3 * H) + j];
                g[j] = sum;
            }
            // uh = h @ U
            for (int j = 0; j < 3 * H; j++) {
                float sum = 0;
                for (int u = 0; u < H; u++) sum += h[u] * U[u * (3 * H) + j];
                g[j] += sum;
            }
            // GRU
            for (int u = 0; u < H; u++) {
                float z = sigmoidf(g[u]);
                float r = sigmoidf(g[H + u]);
                float h_tilde = tanhf(g[2 * H + u]);
                h_new[u] = (1 - z) * h[u] + z * h_tilde;
            }
            memcpy(h, h_new, H * sizeof(float));
        }
        // Output
        for (int cl = 0; cl < C; cl++) {
            float sum = c[cl];
            for (int u = 0; u < H; u++) sum += h[u] * V[u * C + cl];
            logits[cl] = sum;
        }
        // Argmax (first max wins)
        best = 0;
        for (int cl = 1; cl < C; cl++) if (logits[cl] > logits[best]) best = cl;
        put_rec(stdout, &best, 1);
    }
    free(h); free(h_new); free(g); free(logits);
    return 0;
}
```