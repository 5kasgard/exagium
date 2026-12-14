```hypothesis
We propose label-gru: a tiny GRU that processes the 16-byte context sequentially with learned byte embeddings.
A recurrent model can capture variable-length dependencies better than fixed-window MLPs or n-grams,
and should surpass the strong Kneser-Ney baseline (0.5157) on this character-level task.
If dev accuracy is below 0.50 the hypothesis fails.
```

```python
"""label-gru: GRU with byte embeddings for next-char prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Hard-coded hyperparameters chosen on the tuning split (last 20% of train.in)
E = 32        # embedding dim
H = 64        # GRU hidden size
SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 30

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x): return 1.0 / (1.0 + np.exp(-x))

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]          # 16
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters (float32)
    emb = (rng.uniform(-0.1, 0.1, (256, E))).astype(np.float32)

    # GRU weights: [W_z, W_r, W_h] each (E, H), [U_z, U_r, U_h] each (H, H), biases (H,)
    def init_weights(shape):
        return (rng.uniform(-1, 1, shape) * math.sqrt(6.0 / shape[0])).astype(np.float32)

    Wz = init_weights((E, H)); Wr = init_weights((E, H)); Wh = init_weights((E, H))
    Uz = init_weights((H, H)); Ur = init_weights((H, H)); Uh = init_weights((H, H))
    bz = np.zeros(H, np.float32); br = np.zeros(H, np.float32); bh = np.zeros(H, np.float32)

    # Output layer
    V = init_weights((H, C))
    c = np.zeros(C, np.float32)

    params = [emb, Wz, Wr, Wh, Uz, Ur, Uh, bz, br, bh, V, c]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Precompute one-hot targets for speed
    y_onehot = np.zeros((n, C), np.float32)
    y_onehot[np.arange(n), y] = 1.0

    indices = np.arange(n)
    batches_per_epoch = (n + BATCH - 1) // BATCH
    max_batches = min(MAX_EPOCHS * batches_per_epoch, math.ceil(SAMPLES / BATCH))

    for batch_idx in range(max_batches):
        if batch_idx % batches_per_epoch == 0:
            rng.shuffle(indices)
        batch_idx_in_epoch = batch_idx % batches_per_epoch
        start = batch_idx_in_epoch * BATCH
        end = min(start + BATCH, n)
        idx = indices[start:end]
        xb = X[idx]          # (b, 16)
        yb = y_onehot[idx]   # (b, C)
        b = xb.shape[0]

        # Forward pass through time
        h = np.zeros((b, H), np.float32)
        # Store intermediates for backprop
        xs = []      # embedded inputs (b, E)
        zs, rs, hs_tilde, hs_new = [], [], [], []

        for step in range(d):
            x_emb = emb[xb[:, step]]          # (b, E)
            xs.append(x_emb)

            z = sigmoid(x_emb @ Wz + h @ Uz + bz)
            r = sigmoid(x_emb @ Wr + h @ Ur + br)
            h_tilde = np.tanh(x_emb @ Wh + (r * h) @ Uh + bh)
            h_new = (1 - z) * h + z * h_tilde

            zs.append(z); rs.append(r); hs_tilde.append(h_tilde); hs_new.append(h_new)
            h = h_new

        # Output logits and loss
        logits = h @ V + c                      # (b, C)
        logits -= logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.sum(yb * np.log(probs + 1e-12)) / b

        # Backward pass
        dlogits = (probs - yb) / b              # (b, C)
        dV = h.T @ dlogits + L2 * V
        dc = dlogits.sum(axis=0)

        dh_next = dlogits @ V.T                 # (b, H)
        # Gradients for GRU params
        dWz = np.zeros_like(Wz); dWr = np.zeros_like(Wr); dWh = np.zeros_like(Wh)
        dUz = np.zeros_like(Uz); dUr = np.zeros_like(Ur); dUh = np.zeros_like(Uh)
        dbz = np.zeros_like(bz); dbr = np.zeros_like(br); dbh = np.zeros_like(bh)
        demb = np.zeros_like(emb)

        dh = dh_next
        for step in reversed(range(d)):
            z = zs[step]; r = rs[step]; h_tilde = hs_tilde[step]; h_new = hs_new[step]
            h_prev = hs_new[step-1] if step > 0 else np.zeros((b, H), np.float32)
            x_emb = xs[step]
            x_idx = xb[:, step]

            # dh = dh_next + (1-z)*dh_next_from_future? Wait, h_new = (1-z)*h_prev + z*h_tilde
            # So gradient wrt h_prev: (1-z) * dh_new
            # Gradient wrt z: (h_tilde - h_prev) * dh_new
            # Gradient wrt h_tilde: z * dh_new
            dh_z = (h_tilde - h_prev) * dh
            dh_tilde = z * dh

            # z = sigmoid(a_z), a_z = x_emb@Wz + h_prev@Uz + bz
            dz = dh_z * z * (1 - z)
            dWz += x_emb.T @ dz
            dUz += h_prev.T @ dz
            dbz += dz.sum(axis=0)
            dx_emb_z = dz @ Wz.T
            dh_prev_z = dz @ Uz.T

            # r = sigmoid(a_r)
            dr = (dh_tilde * (1 - h_tilde**2)) * (h_prev @ Uh.T)  # wait, h_tilde = tanh(x_emb@Wh + (r*h_prev)@Uh + bh)
            # Let a_h = x_emb@Wh + (r*h_prev)@Uh + bh
            # dh_tilde/da_h = 1 - h_tilde^2
            # da_h/dr = h_prev @ Uh.T
            # So dr = dh_tilde * (1 - h_tilde^2) * (h_prev @ Uh.T)
            da_h = dh_tilde * (1 - h_tilde**2)
            dr = da_h @ (h_prev @ Uh.T)  # (b, H) @ (H, H)? No: h_prev is (b,H), Uh is (H,H) -> (b,H)
            # Actually: da_h/dr = h_prev @ Uh  (each row of h_prev times Uh) -> (b,H)
            # So dr = sum over H? Wait, r is (b,H), h_prev is (b,H), Uh is (H,H).
            # a_h = x_emb@Wh + (r * h_prev) @ Uh + bh
            # d(a_h)/d(r) = h_prev * Uh? Elementwise: a_h_i = sum_j (r_j * h_prev_j) * Uh_{j,i}
            # So d(a_h_i)/d(r_k) = h_prev_k * Uh_{k,i}
            # Then dr_k = sum_i da_h_i * h_prev_k * Uh_{k,i} = h_prev_k * sum_i da_h_i * Uh_{k,i}
            # So dr = h_prev * (da_h @ Uh.T)   (elementwise multiply)
            dr = h_prev * (da_h @ Uh.T)

            dr_sig = dr * r * (1 - r)
            dWr += x_emb.T @ dr_sig
            dUr += h_prev.T @ dr_sig
            dbr += dr_sig.sum(axis=0)
            dx_emb_r = dr_sig @ Wr.T
            dh_prev_r = dr_sig @ Ur.T

            # h_tilde = tanh(a_h)
            # da_h already computed
            dWh += x_emb.T @ da_h
            dUh += (r * h_prev).T @ da_h
            dbh += da_h.sum(axis=0)
            dx_emb_h = da_h @ Wh.T
            dh_prev_h = (da_h @ Uh.T) * r

            # Combine dx_emb
            dx_emb = dx_emb_z + dx_emb_r + dx_emb_h
            # Accumulate embedding gradients
            for i in range(b):
                demb[x_idx[i]] += dx_emb[i]

            # Combine dh_prev
            dh = (1 - z) * dh + dh_prev_z + dh_prev_r + dh_prev_h

        grads = [demb, dWz, dWr, dWh, dUz, dUr, dUh, dbz, dbr, dbh, dV, dc]

        # Adam update
        t += 1
        for i, (p, g) in enumerate(zip(params, grads)):
            m[i] = 0.9 * m[i] + 0.1 * g
            v[i] = 0.999 * v[i] + 0.001 * g * g
            m_hat = m[i] / (1 - 0.9 ** t)
            v_hat = v[i] / (1 - 0.999 ** t)
            p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    # Magic: 0x47525531 ('GRU1'), d, E, H, C
    magic = 0x47525531
    out = struct.pack("<5i", magic, d, E, H, C)
    out += emb.astype("<f4").tobytes()
    out += Wz.astype("<f4").tobytes()
    out += Wr.astype("<f4").tobytes()
    out += Wh.astype("<f4").tobytes()
    out += Uz.astype("<f4").tobytes()
    out += Ur.astype("<f4").tobytes()
    out += Uh.astype("<f4").tobytes()
    out += bz.astype("<f4").tobytes()
    out += br.astype("<f4").tobytes()
    out += bh.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    out += c.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-gru inference: ./infer weights.bin in.rec N
 * GRU with byte embeddings. Input: 16-byte records. Output: 1-byte class index. */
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
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x47525531) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || E != 32 || H != 64 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }

    // Expected size: 20 + 4*(256*E + 3*E*H + 3*H*H + 3*H + H*C + C)
    long expected = 20 +
        4L * (256L * E +
              3L * E * H +
              3L * H * H +
              3L * H +
              1L * H * C +
              C);
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld vs %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(wb + 20);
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
    const float *V  = p; p += H * C;
    const float *c  = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Temporary buffers
    float h[64];
    float h_prev[64];
    float x_emb[32];
    float z[64], r[64], h_tilde[64];
    float logits[65];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(h, 0, sizeof(h));

        for (int step = 0; step < d; step++) {
            // embedding lookup
            const float *e = emb + xi[step] * E;
            memcpy(x_emb, e, E * sizeof(float));

            // GRU step
            // z = sigmoid(x_emb @ Wz + h @ Uz + bz)
            // r = sigmoid(x_emb @ Wr + h @ Ur + br)
            // h_tilde = tanh(x_emb @ Wh + (r * h) @ Uh + bh)
            // h_new = (1 - z) * h + z * h_tilde

            memcpy(h_prev, h, H * sizeof(float));

            // compute z
            for (int j = 0; j < H; j++) {
                float sum = bz[j];
                for (int k = 0; k < E; k++) sum += x_emb[k] * Wz[k * H + j];
                for (int k = 0; k < H; k++) sum += h_prev[k] * Uz[k * H + j];
                z[j] = sigmoid(sum);
            }
            // compute r
            for (int j = 0; j < H; j++) {
                float sum = br[j];
                for (int k = 0; k < E; k++) sum += x_emb[k] * Wr[k * H + j];
                for (int k = 0; k < H; k++) sum += h_prev[k] * Ur[k * H + j];
                r[j] = sigmoid(sum);
            }
            // compute h_tilde
            for (int j = 0; j < H; j++) {
                float sum = bh[j];
                for (int k = 0; k < E; k++) sum += x_emb[k] * Wh[k * H + j];
                for (int k = 0; k < H; k++) sum += r[k] * h_prev[k] * Uh[k * H + j];
                h_tilde[j] = tanh_f(sum);
            }
            // update h
            for (int j = 0; j < H; j++) {
                h[j] = (1.0f - z[j]) * h_prev[j] + z[j] * h_tilde[j];
            }
        }

        // output layer
        for (int j = 0; j < C; j++) {
            float sum = c[j];
            for (int k = 0; k < H; k++) sum += h[k] * V[k * C + j];
            logits[j] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int j = 1; j < C; j++) if (logits[j] > logits[best]) best = (unsigned char)j;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```