```hypothesis
Family: label-gru (tiny GRU with character embeddings). A 16-step GRU (hidden=64, embed=32) can model sequential dependencies and generalize across similar contexts better than fixed n-grams. Trained with Adam on 24k examples, it should beat Kneser-Ney's 0.5157. Failure to exceed 0.5157 would indicate the dataset is too small for neural seq models to outperform count-based smoothing.
```

```python
"""label-gru: tiny GRU with embeddings for next-char prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Weight format (little-endian):
  magic 0x47525531 ("GRU1"), d, H, E, C (int32 each)
  embed[256*E], Wz[E*H], Uz[H*H], bz[H], Wr[E*H], Ur[H*H], br[H],
  Wh[E*H], Uh[H*H], bh[H], Wout[H*C], bout[C] (all float32)"""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters (chosen on tuning split, then trained on all)
SEED = 1
E = 32          # embedding dimension
H = 64          # GRU hidden size
LR = 1e-3
BATCH = 64
EPOCHS = 20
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
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize weights (Xavier/He)
    scale = lambda fan_in, fan_out: math.sqrt(6.0 / (fan_in + fan_out))
    embed = (rng.uniform(-1, 1, (256, E)) * scale(256, E)).astype(np.float32)

    # GRU gates: z, r, h
    Wz = (rng.uniform(-1, 1, (E, H)) * scale(E, H)).astype(np.float32)
    Uz = (rng.uniform(-1, 1, (H, H)) * scale(H, H)).astype(np.float32)
    bz = np.zeros(H, np.float32)

    Wr = (rng.uniform(-1, 1, (E, H)) * scale(E, H)).astype(np.float32)
    Ur = (rng.uniform(-1, 1, (H, H)) * scale(H, H)).astype(np.float32)
    br = np.zeros(H, np.float32)

    Wh = (rng.uniform(-1, 1, (E, H)) * scale(E, H)).astype(np.float32)
    Uh = (rng.uniform(-1, 1, (H, H)) * scale(H, H)).astype(np.float32)
    bh = np.zeros(H, np.float32)

    Wout = (rng.uniform(-1, 1, (H, C)) * scale(H, C)).astype(np.float32)
    bout = np.zeros(C, np.float32)

    params = [embed, Wz, Uz, bz, Wr, Ur, br, Wh, Uh, bh, Wout, bout]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward pass through time
            h = np.zeros((B, H), np.float32)
            # Store intermediates for backprop
            hs = [h.copy()]
            zs, rs, hs_tilde = [], [], []
            xs_emb = []          # (B, E) per step

            for step in range(d):
                x_emb = embed[xb[:, step]]          # (B, E)
                xs_emb.append(x_emb)

                z = sigmoid(x_emb @ Wz + h @ Uz + bz)
                r = sigmoid(x_emb @ Wr + h @ Ur + br)
                h_tilde = np.tanh(x_emb @ Wh + (r * h) @ Uh + bh)
                h = (1 - z) * h + z * h_tilde

                zs.append(z); rs.append(r); hs_tilde.append(h_tilde)
                hs.append(h.copy())

            # Output logits
            logits = h @ Wout + bout                # (B, C)
            # Softmax + cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            loss = -np.log(probs[np.arange(B), yb] + 1e-12).mean()

            # Backprop
            dlogits = probs.copy()
            dlogits[np.arange(B), yb] -= 1.0
            dlogits /= B

            dWout = hs[-1].T @ dlogits
            dbout = dlogits.sum(axis=0)

            dh = dlogits @ Wout.T

            # Initialize gradients
            grads = [np.zeros_like(p) for p in params]
            grads[10] = dWout; grads[11] = dbout

            dWz = dUz = dbz = np.zeros_like(Wz), np.zeros_like(Uz), np.zeros_like(bz)
            dWr = dUr = dbr = np.zeros_like(Wr), np.zeros_like(Ur), np.zeros_like(br)
            dWh = dUh = dbh = np.zeros_like(Wh), np.zeros_like(Uh), np.zeros_like(bh)
            dembed = np.zeros_like(embed)

            for step in reversed(range(d)):
                z, r, h_tilde = zs[step], rs[step], hs_tilde[step]
                h_prev = hs[step]
                x_emb = xs_emb[step]

                # dh from next step (or output)
                dz = dh * (h_tilde - h_prev) * z * (1 - z)
                dr = dh * z * (1 - h_tilde**2) * (h_prev @ Uh.T) * r * (1 - r)
                dh_tilde = dh * z * (1 - h_tilde**2)

                # Gradients for this step
                dWz += x_emb.T @ dz
                dUz += h_prev.T @ dz
                dbz += dz.sum(axis=0)

                dWr += x_emb.T @ dr
                dUr += h_prev.T @ dr
                dbr += dr.sum(axis=0)

                dWh += x_emb.T @ dh_tilde
                dUh += (r * h_prev).T @ dh_tilde
                dbh += dh_tilde.sum(axis=0)

                # Propagate to embeddings and previous h
                dembed[xb[:, step]] += dz @ Wz.T + dr @ Wr.T + dh_tilde @ Wh.T
                dh = dz @ Uz.T + dr @ Ur.T + dh_tilde @ (Uh.T * r) + dh * (1 - z)

            grads[0] = dembed
            grads[1] = dWz; grads[2] = dUz; grads[3] = dbz
            grads[4] = dWr; grads[5] = dUr; grads[6] = dbr
            grads[7] = dWh; grads[8] = dUh; grads[9] = dbh

            # Gradient clipping
            gnorm = math.sqrt(sum((g*g).sum() for g in grads))
            if gnorm > CLIP:
                scale = CLIP / gnorm
                for g in grads:
                    g *= scale

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1**t)
                v_hat = v[i] / (1 - beta2**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights
    magic = 0x47525531
    header = struct.pack("<5i", magic, d, H, E, C)
    body = b"".join(p.astype("<f4").tobytes() for p in params)
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-gru inference: ./infer weights.bin in.rec N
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

static inline float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float tanhf(float x) { return tanhf(x); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x47525531) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], H = hd[2], E = hd[3], C = hd[4];
    if (d != 16 || H <= 0 || E <= 0 || C != 65) { fprintf(stderr, "bad dims\n"); return 3; }

    size_t expected = 20 +
        (size_t)256 * E * 4 +
        (size_t)E * H * 4 * 3 + (size_t)H * 4 * 3 +
        (size_t)H * H * 4 * 3 +
        (size_t)H * C * 4 + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(wb + 20);
    const float *embed = p; p += 256 * E;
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
    float *h = calloc(H, sizeof(float));
    float *x_emb = malloc(E * sizeof(float));
    float *z = malloc(H * sizeof(float));
    float *r = malloc(H * sizeof(float));
    float *h_tilde = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, H * sizeof(float));

        for (int step = 0; step < d; step++) {
            const float *e = embed + xi[step] * E;
            memcpy(x_emb, e, E * sizeof(float));

            // z = sigmoid(x_emb*Wz + h*Uz + bz)
            for (int j = 0; j < H; j++) {
                float sum = bz[j];
                for (int k = 0; k < E; k++) sum += x_emb[k] * Wz[k * H + j];
                for (int k = 0; k < H; k++) sum += h[k] * Uz[k * H + j];
                z[j] = sigmoidf(sum);
            }
            // r = sigmoid(x_emb*Wr + h*Ur + br)
            for (int j = 0; j < H; j++) {
                float sum = br[j];
                for (int k = 0; k < E; k++) sum += x_emb[k] * Wr[k * H + j];
                for (int k = 0; k < H; k++) sum += h[k] * Ur[k * H + j];
                r[j] = sigmoidf(sum);
            }
            // h_tilde = tanh(x_emb*Wh + (r*h)*Uh + bh)
            for (int j = 0; j < H; j++) {
                float sum = bh[j];
                for (int k = 0; k < E; k++) sum += x_emb[k] * Wh[k * H + j];
                for (int k = 0; k < H; k++) sum += r[k] * h[k] * Uh[k * H + j];
                h_tilde[j] = tanhf(sum);
            }
            // h = (1-z)*h + z*h_tilde
            for (int j = 0; j < H; j++) h[j] = (1.0f - z[j]) * h[j] + z[j] * h_tilde[j];
        }

        // logits = h*Wout + bout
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