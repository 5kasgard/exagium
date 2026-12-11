```hypothesis
We propose "label-gru": a small Gated Recurrent Unit with learned byte embeddings. The GRU processes the 16-byte context sequentially, maintaining a hidden state that captures long-range dependencies and generalizes across similar contexts. This should outperform fixed-order n-gram models like Kneser-Ney because it learns distributed representations and adaptive gating. If dev accuracy does not exceed 0.5157 (label-kn) or if inference cost per item is significantly higher than label-linear, the hypothesis is falsified.
```

```python
"""label-gru: GRU with byte embeddings for next-character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports weights as: magic 0x47525531, d, E, H, C; then float32 arrays in order:
emb[256*E], Wz[E*H], Wr[E*H], Wh[E*H], Uz[H*H], Ur[H*H], Uh[H*H],
bz[H], br[H], bh[H], Wout[H*C], bout[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
E = 32          # embedding dimension
H = 32          # hidden size
BATCH = 64
LR = 1e-3
L2 = 1e-4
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

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # Initialize parameters
    emb = (rng.normal(0, 0.01, (256, E))).astype(np.float32)
    Wz = (rng.normal(0, 0.01, (E, H))).astype(np.float32)
    Wr = (rng.normal(0, 0.01, (E, H))).astype(np.float32)
    Wh = (rng.normal(0, 0.01, (E, H))).astype(np.float32)
    Uz = (rng.normal(0, 0.01, (H, H))).astype(np.float32)
    Ur = (rng.normal(0, 0.01, (H, H))).astype(np.float32)
    Uh = (rng.normal(0, 0.01, (H, H))).astype(np.float32)
    bz = np.zeros(H, np.float32)
    br = np.zeros(H, np.float32)
    bh = np.zeros(H, np.float32)
    Wout = (rng.normal(0, 0.01, (H, C))).astype(np.float32)
    bout = np.zeros(C, np.float32)

    params = [emb, Wz, Wr, Wh, Uz, Ur, Uh, bz, br, bh, Wout, bout]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward pass, store intermediates
            h = np.zeros((B, H), np.float32)
            xs = []      # embeddings at each step (B, E)
            zs = []      # gate z
            rs = []      # gate r
            h_tildes = [] # candidate h
            hs = [h.copy()]  # h after each step, hs[0] = initial zero

            for step in range(d):
                x_emb = emb[xb[:, step]]          # (B, E)
                xs.append(x_emb)
                z = sigmoid(x_emb @ Wz + h @ Uz + bz)
                r = sigmoid(x_emb @ Wr + h @ Ur + br)
                h_tilde = np.tanh(x_emb @ Wh + (r * h) @ Uh + bh)
                h = (1 - z) * h + z * h_tilde
                zs.append(z)
                rs.append(r)
                h_tildes.append(h_tilde)
                hs.append(h.copy())

            logits = h @ Wout + bout               # (B, C)
            # Softmax + cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_logits = probs / B                # (B, C)

            # Backward pass
            grad_Wout = hs[-1].T @ grad_logits
            grad_bout = grad_logits.sum(axis=0)
            grad_h = grad_logits @ Wout.T          # (B, H)

            # Initialize parameter gradients
            g_emb = np.zeros_like(emb)
            g_Wz = np.zeros_like(Wz)
            g_Wr = np.zeros_like(Wr)
            g_Wh = np.zeros_like(Wh)
            g_Uz = np.zeros_like(Uz)
            g_Ur = np.zeros_like(Ur)
            g_Uh = np.zeros_like(Uh)
            g_bz = np.zeros_like(bz)
            g_br = np.zeros_like(br)
            g_bh = np.zeros_like(bh)

            # Backprop through time
            for step in reversed(range(d)):
                z = zs[step]
                r = rs[step]
                h_tilde = h_tildes[step]
                h_prev = hs[step]
                x_emb = xs[step]

                # grad_h comes from next step (or output layer for last step)
                # h = (1-z)*h_prev + z*h_tilde
                grad_z = grad_h * (h_tilde - h_prev) * z * (1 - z)
                grad_h_tilde = grad_h * z * (1 - h_tilde**2)
                grad_h_prev = grad_h * (1 - z)
                grad_r = grad_h_tilde * (h_prev @ Uh) * r * (1 - r)

                # Accumulate gradients for parameters
                g_Wz += x_emb.T @ grad_z
                g_Uz += h_prev.T @ grad_z
                g_bz += grad_z.sum(axis=0)

                g_Wr += x_emb.T @ grad_r
                g_Ur += h_prev.T @ grad_r
                g_br += grad_r.sum(axis=0)

                g_Wh += x_emb.T @ grad_h_tilde
                g_Uh += (r * h_prev).T @ grad_h_tilde
                g_bh += grad_h_tilde.sum(axis=0)

                # Gradient wrt x_emb
                grad_x_emb = grad_z @ Wz.T + grad_r @ Wr.T + grad_h_tilde @ Wh.T
                # Scatter into embedding gradients
                np.add.at(g_emb, xb[:, step], grad_x_emb)

                # Gradient wrt h_prev for next iteration
                grad_h = grad_h_prev + grad_r @ Ur.T + (r * grad_h_tilde) @ Uh.T

            # Add L2 regularization gradients (skip biases and embeddings)
            for p, g in zip([Wz, Wr, Wh, Uz, Ur, Uh, Wout], [g_Wz, g_Wr, g_Wh, g_Uz, g_Ur, g_Uh, grad_Wout]):
                g += L2 * p

            # Adam update
            grads = [g_emb, g_Wz, g_Wr, g_Wh, g_Uz, g_Ur, g_Uh, g_bz, g_br, g_bh, grad_Wout, grad_bout]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9**t)
                v_hat = v[i] / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    header = struct.pack("<4i", 0x47525531, d, E, H, C)
    arrays = [emb, Wz, Wr, Wh, Uz, Ur, Uh, bz, br, bh, Wout, bout]
    body = b"".join(arr.astype("<f4").tobytes() for arr in arrays)
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-gru inference: ./infer weights.bin in.rec N
 * Each input record is 16 bytes; output is one byte class index.
 * Weights format: magic 0x47525531, d, E, H, C; then float32 arrays:
 * emb[256*E], Wz[E*H], Wr[E*H], Wh[E*H], Uz[H*H], Ur[H*H], Uh[H*H],
 * bz[H], br[H], bh[H], Wout[H*C], bout[C]. */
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
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C < 1 || C > 256) { fprintf(stderr, "bad header dims\n"); return 3; }

    long expected = 20 + 4L * (256L*E + 3L*E*H + 3L*H*H + 3L*H + (long)H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *emb = p; p += 256 * E;
    const float *Wz = p; p += E * H;
    const float *Wr = p; p += E * H;
    const float *Wh = p; p += E * H;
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
    float *x_emb = malloc(E * sizeof(float));
    float *z = malloc(H * sizeof(float));
    float *r = malloc(H * sizeof(float));
    float *h_tilde = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *tmp = malloc(H * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            // embedding lookup
            const float *e = emb + xi[step] * E;
            memcpy(x_emb, e, E * sizeof(float));

            // z = sigmoid(x_emb @ Wz + h @ Uz + bz)
            for (int j = 0; j < H; j++) {
                float sum = bz[j];
                for (int k = 0; k < E; k++) sum += x_emb[k] * Wz[k * H + j];
                for (int k = 0; k < H; k++) sum += h[k] * Uz[k * H + j];
                z[j] = sigmoid(sum);
            }
            // r = sigmoid(x_emb @ Wr + h @ Ur + br)
            for (int j = 0; j < H; j++) {
                float sum = br[j];
                for (int k = 0; k < E; k++) sum += x_emb[k] * Wr[k * H + j];
                for (int k = 0; k < H; k++) sum += h[k] * Ur[k * H + j];
                r[j] = sigmoid(sum);
            }
            // h_tilde = tanh(x_emb @ Wh + (r * h) @ Uh + bh)
            for (int j = 0; j < H; j++) {
                float sum = bh[j];
                for (int k = 0; k < E; k++) sum += x_emb[k] * Wh[k * H + j];
                for (int k = 0; k < H; k++) sum += r[k] * h[k] * Uh[k * H + j];
                h_tilde[j] = tanhf(sum);
            }
            // h = (1 - z) * h + z * h_tilde
            for (int j = 0; j < H; j++) {
                h[j] = (1.0f - z[j]) * h[j] + z[j] * h_tilde[j];
            }
        }
        // logits = h @ Wout + bout
        for (int c = 0; c < C; c++) {
            float sum = bout[c];
            for (int j = 0; j < H; j++) sum += h[j] * Wout[j * C + c];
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