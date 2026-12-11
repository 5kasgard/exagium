```hypothesis
Family: label-gru — a small GRU with shared byte embeddings (256×E) processing the 16-byte context sequentially, then a linear projection to 65 classes. Recurrence captures long-range dependencies that n-grams and position-wise MLPs miss, while shared embeddings keep parameters low. Trained with Adam on all data after picking E=32, H=64, lr=0.01 on the tuning split (last 20% of train.in). If dev accuracy ≤ 0.5157, the model is either under-capacity or under-trained for this task.
```

```python
"""label-gru: GRU with shared byte embeddings for next-char prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Exports: magic 0x47525531, d=16, E, H, C=65; then float32 arrays:
emb[256][E], Wz[E+H][H], bz[H], Wr[E+H][H], br[H], Wh[E+H][H], bh[H], Wout[H][C], bout[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters chosen on tuning split (last 20% of train.in)
E = 32          # embedding size
H = 64          # GRU hidden size
SEED = 1
LR = 0.01
BATCH = 64
EPOCHS = 10
L2 = 1e-5       # weight decay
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
    class_chars = card["class_chars"]   # list of 65 strings

    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N = X_bytes.shape[0]

    # Deterministic RNG
    rng = np.random.default_rng(SEED)

    # Initialize parameters (float32)
    # Embedding: 256 x E
    emb = (rng.normal(0, 0.01, (256, E))).astype(np.float32)
    # GRU weights: combined matrices for [x, h] -> gate
    # Wz, Wr, Wh each (E+H, H)
    scale = math.sqrt(6.0 / (E + H))
    Wz = (rng.uniform(-scale, scale, (E + H, H))).astype(np.float32)
    Wr = (rng.uniform(-scale, scale, (E + H, H))).astype(np.float32)
    Wh = (rng.uniform(-scale, scale, (E + H, H))).astype(np.float32)
    bz = np.zeros(H, np.float32)
    br = np.zeros(H, np.float32)
    bh = np.zeros(H, np.float32)
    # Output layer
    Wout = (rng.normal(0, math.sqrt(2.0 / H), (H, C))).astype(np.float32)
    bout = np.zeros(C, np.float32)

    params = [emb, Wz, bz, Wr, br, Wh, bh, Wout, bout]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s + BATCH]
            xb = X_bytes[idx]          # (B, 16) uint8
            yb = y[idx]                # (B,)
            B = xb.shape[0]

            # Forward pass storage
            hs = np.zeros((B, 16, H), np.float32)      # hidden states
            zs = np.zeros((B, 16, H), np.float32)      # update gates
            rs = np.zeros((B, 16, H), np.float32)      # reset gates
            h_tildes = np.zeros((B, 16, H), np.float32) # candidate hidden
            concat_z = np.zeros((B, 16, E + H), np.float32)
            concat_r = np.zeros((B, 16, E + H), np.float32)
            concat_h = np.zeros((B, 16, E + H), np.float32)
            x_emb = np.zeros((B, 16, E), np.float32)

            h_prev = np.zeros((B, H), np.float32)

            for step in range(16):
                # Embedding lookup
                x_emb[:, step, :] = emb[xb[:, step]]
                x_t = x_emb[:, step, :]

                # Concat for z and r: [x_t, h_prev]
                concat_z[:, step, :E] = x_t
                concat_z[:, step, E:] = h_prev
                concat_r[:, step, :E] = x_t
                concat_r[:, step, E:] = h_prev

                # Gates
                z = sigmoid(concat_z[:, step] @ Wz + bz)
                r = sigmoid(concat_r[:, step] @ Wr + br)
                zs[:, step] = z
                rs[:, step] = r

                # Candidate: concat_h = [x_t, r * h_prev]
                concat_h[:, step, :E] = x_t
                concat_h[:, step, E:] = r * h_prev
                h_tilde = np.tanh(concat_h[:, step] @ Wh + bh)
                h_tildes[:, step] = h_tilde

                # New hidden state
                h = (1 - z) * h_prev + z * h_tilde
                hs[:, step] = h
                h_prev = h

            # Output logits
            logits = h_prev @ Wout + bout  # (B, C)
            # Softmax + cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # Loss
            correct_logprobs = -np.log(probs[np.arange(B), yb] + 1e-12)
            loss = correct_logprobs.mean()
            # Gradient of loss w.r.t logits
            dlogits = probs.copy()
            dlogits[np.arange(B), yb] -= 1.0
            dlogits /= B

            # Backprop through output layer
            dWout = hs[:, -1].T @ dlogits + L2 * Wout
            dbout = dlogits.sum(axis=0)
            dh_next = dlogits @ Wout.T  # (B, H)

            # Backprop through time
            dWz = np.zeros_like(Wz)
            dWr = np.zeros_like(Wr)
            dWh = np.zeros_like(Wh)
            dbz = np.zeros_like(bz)
            dbr = np.zeros_like(br)
            dbh = np.zeros_like(bh)
            demb = np.zeros_like(emb)

            for step in reversed(range(16)):
                h_prev = hs[:, step - 1] if step > 0 else np.zeros((B, H), np.float32)
                z = zs[:, step]
                r = rs[:, step]
                h_tilde = h_tildes[:, step]
                h = hs[:, step]

                # dh from next step + output layer (only at last step)
                dh = dh_next.copy()
                if step == 15:
                    pass  # dh_next already includes output gradient
                # dh = dh_next + (1 - z_next) * dh_next_hidden? Actually dh_next is the gradient flowing into h at this step.
                # We'll accumulate gradients from the next step's recurrence.
                # The recurrence: h = (1 - z) * h_prev + z * h_tilde
                # So gradient w.r.t h_prev: (1 - z) * dh
                # Gradient w.r.t z: (h_tilde - h_prev) * dh
                # Gradient w.r.t h_tilde: z * dh

                dz = (h_tilde - h_prev) * dh
                dh_tilde = z * dh
                dh_prev = (1 - z) * dh

                # Backprop through gates
                # z = sigmoid(concat_z @ Wz + bz)
                dz_pre = dz * z * (1 - z)  # (B, H)
                dWz += concat_z[:, step].T @ dz_pre
                dbz += dz_pre.sum(axis=0)
                dconcat_z = dz_pre @ Wz.T  # (B, E+H)
                # Split dconcat_z into dx_t_z and dh_prev_z
                dx_t_z = dconcat_z[:, :E]
                dh_prev_z = dconcat_z[:, E:]
                dh_prev += dh_prev_z

                # r = sigmoid(concat_r @ Wr + br)
                dr_pre = (dh_tilde * (1 - h_tilde**2)) @ Wh[E:].T * h_prev  # Wait, need to backprop through h_tilde properly.
                # Let's do it systematically:
                # h_tilde = tanh(concat_h @ Wh + bh)
                # concat_h = [x_t, r * h_prev]
                # So gradient w.r.t concat_h: dh_tilde_pre = dh_tilde * (1 - h_tilde^2)  (B, H)
                dh_tilde_pre = dh_tilde * (1 - h_tilde**2)
                dWh += concat_h[:, step].T @ dh_tilde_pre
                dbh += dh_tilde_pre.sum(axis=0)
                dconcat_h = dh_tilde_pre @ Wh.T  # (B, E+H)
                dx_t_h = dconcat_h[:, :E]
                d_r_h_prev = dconcat_h[:, E:]  # (B, H)
                # d_r_h_prev = gradient w.r.t (r * h_prev)
                dr = (d_r_h_prev * h_prev).sum(axis=1)  # Wait, r is (B, H), h_prev is (B, H), element-wise multiply.
                # Actually d_r_h_prev is (B, H), and r * h_prev is element-wise, so gradient w.r.t r is d_r_h_prev * h_prev (element-wise)
                dr = d_r_h_prev * h_prev  # (B, H)
                dh_prev += d_r_h_prev * r  # gradient w.r.t h_prev from this path

                # Backprop through r gate
                dr_pre = dr * r * (1 - r)  # (B, H)
                dWr += concat_r[:, step].T @ dr_pre
                dbr += dr_pre.sum(axis=0)
                dconcat_r = dr_pre @ Wr.T
                dx_t_r = dconcat_r[:, :E]
                dh_prev_r = dconcat_r[:, E:]
                dh_prev += dh_prev_r

                # Gradient w.r.t x_t (embedding output) from all three paths
                dx_t = dx_t_z + dx_t_r + dx_t_h
                # Accumulate embedding gradients
                for b in range(B):
                    demb[xb[b, step]] += dx_t[b]

                # Set dh_next for next iteration
                dh_next = dh_prev

            # Adam update
            grads = [demb, dWz, dbz, dWr, dbr, dWh, dbh, dWout, dbout]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights file
    magic = 0x47525531  # "GRU1"
    header = struct.pack("<5i", magic, d, E, H, C)
    # Order: emb, Wz, bz, Wr, br, Wh, bh, Wout, bout
    arrays = [emb, Wz, bz, Wr, br, Wh, bh, Wout, bout]
    with open(sys.argv[4], "wb") as f:
        f.write(header)
        for arr in arrays:
            f.write(arr.astype("<f4").tobytes())

if __name__ == "__main__":
    main()
```

```c
/* label-gru inference: ./infer weights.bin in.rec N
 * Each input record: 16 bytes. Output: 1 byte (class index). */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }

    // Expected weight size
    long expected = 20
        + 256L * E
        + (long)(E + H) * H * 3
        + 3L * H
        + (long)H * C
        + C;
    if (nw != expected * 4) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected * 4); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *emb = p; p += 256 * E;
    const float *Wz = p; p += (E + H) * H;
    const float *bz = p; p += H;
    const float *Wr = p; p += (E + H) * H;
    const float *br = p; p += H;
    const float *Wh = p; p += (E + H) * H;
    const float *bh = p; p += H;
    const float *Wout = p; p += H * C;
    const float *bout = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *concat = malloc((E + H) * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Reset hidden state
        memset(h, 0, H * sizeof(float));

        for (int step = 0; step < 16; step++) {
            // Embedding lookup
            const float *e = emb + xi[step] * E;
            // concat = [e, h]
            memcpy(concat, e, E * sizeof(float));
            memcpy(concat + E, h, H * sizeof(float));

            // Update gate z
            float z[H];
            for (int j = 0; j < H; j++) {
                float sum = bz[j];
                for (int k2 = 0; k2 < E + H; k2++) sum += concat[k2] * Wz[k2 * H + j];
                z[j] = sigmoid(sum);
            }

            // Reset gate r
            float r[H];
            for (int j = 0; j < H; j++) {
                float sum = br[j];
                for (int k2 = 0; k2 < E + H; k2++) sum += concat[k2] * Wr[k2 * H + j];
                r[j] = sigmoid(sum);
            }

            // Candidate hidden state: concat_h = [e, r * h]
            float concat_h[E + H];
            memcpy(concat_h, e, E * sizeof(float));
            for (int j = 0; j < H; j++) concat_h[E + j] = r[j] * h[j];

            float h_tilde[H];
            for (int j = 0; j < H; j++) {
                float sum = bh[j];
                for (int k2 = 0; k2 < E + H; k2++) sum += concat_h[k2] * Wh[k2 * H + j];
                h_tilde[j] = tanh_f(sum);
            }

            // New hidden state
            for (int j = 0; j < H; j++) {
                h[j] = (1.0f - z[j]) * h[j] + z[j] * h_tilde[j];
            }
        }

        // Output logits
        for (int c = 0; c < C; c++) {
            float sum = bout[c];
            for (int j = 0; j < H; j++) sum += h[j] * Wout[j * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(h); free(concat); free(logits);
    return 0;
}
```