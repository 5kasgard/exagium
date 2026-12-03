```hypothesis
Family: label-rnn (small recurrent net with shared embeddings). A GRU-like RNN can model variable-length dependencies in the 16‑character context and generalize better than fixed n‑grams. With shared embeddings and a hidden size of 128 it has enough capacity to beat Kneser‑Ney (0.5157) on this character‑level task. If dev accuracy stays ≤0.5157 or inference cost exceeds label‑kn, the hypothesis fails.
```

```python
"""label-rnn: a small recurrent network with shared embeddings for next-char prediction.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: 256*D embedding -> 16-step GRU (hidden H) -> linear to C classes.
Exported weights: magic 0x524E4E, d, D, H, C; then float32 arrays in order:
  emb[256][D], W_z[D+H][H], W_r[D+H][H], W_h[D+H][H], b_z[H], b_r[H], b_h[H], W_out[H][C], b_out[C]."""
import json, math, struct, sys

import numpy as np

D = 64          # embedding dimension
H = 128         # GRU hidden size
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 600000, 100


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
    d, C = X.shape[1], card["classes"]
    rng = np.random.default_rng(SEED)

    # Initialize parameters
    scale_emb = 1.0 / math.sqrt(D)
    emb = (rng.normal(0, scale_emb, (256, D))).astype(np.float32)

    def xavier(in_dim, out_dim):
        return (rng.uniform(-1, 1, (in_dim, out_dim)) * math.sqrt(6.0 / (in_dim + out_dim))).astype(np.float32)

    W_z = xavier(D + H, H)
    W_r = xavier(D + H, H)
    W_h = xavier(D + H, H)
    b_z = np.zeros(H, np.float32)
    b_r = np.zeros(H, np.float32)
    b_h = np.zeros(H, np.float32)
    W_out = xavier(H, C)
    b_out = np.zeros(C, np.float32)

    params = [emb, W_z, W_r, W_h, b_z, b_r, b_h, W_out, b_out]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    steps_per_epoch = (n + BATCH - 1) // BATCH
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]          # (B, d)
            yy = y[idx]         # (B,)
            B = x.shape[0]

            # Forward pass: store activations for BPTT
            e = emb[x]          # (B, d, D)
            h = np.zeros((B, H), np.float32)
            z_gate = np.zeros((B, d, H), np.float32)
            r_gate = np.zeros((B, d, H), np.float32)
            h_tilde = np.zeros((B, d, H), np.float32)
            h_seq = np.zeros((B, d + 1, H), np.float32)
            h_seq[:, 0] = h

            for step in range(d):
                x_t = e[:, step]                     # (B, D)
                concat = np.concatenate([x_t, h], axis=1)   # (B, D+H)
                z = sigmoid(concat @ W_z + b_z)        # (B, H)
                r = sigmoid(concat @ W_r + b_r)
                concat_r = np.concatenate([x_t, r * h], axis=1)
                h_t = np.tanh(concat_r @ W_h + b_h)
                h = (1 - z) * h + z * h_t
                z_gate[:, step] = z
                r_gate[:, step] = r
                h_tilde[:, step] = h_t
                h_seq[:, step + 1] = h

            logits = h @ W_out + b_out                # (B, C)
            # Softmax + cross-entropy gradient
            max_log = logits.max(axis=1, keepdims=True)
            exp_log = np.exp(logits - max_log)
            probs = exp_log / exp_log.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            probs /= B                                 # dL/dlogits

            # Output layer gradients
            dW_out = h.T @ probs
            db_out = probs.sum(axis=0)
            dh = probs @ W_out.T                       # (B, H)

            # BPTT through GRU
            dW_z = np.zeros_like(W_z)
            dW_r = np.zeros_like(W_r)
            dW_h = np.zeros_like(W_h)
            db_z = np.zeros_like(b_z)
            db_r = np.zeros_like(b_r)
            db_h = np.zeros_like(b_h)
            demb = np.zeros_like(emb)

            for step in reversed(range(d)):
                z = z_gate[:, step]
                r = r_gate[:, step]
                h_t = h_tilde[:, step]
                h_prev = h_seq[:, step]
                h_cur = h_seq[:, step + 1]
                x_t = e[:, step]

                # dh_cur = dh from above + gradient from next step (already accumulated in dh)
                # dh_cur is the gradient wrt h_cur (which is h at this step)
                # We have: h_cur = (1-z)*h_prev + z*h_t
                dh_t = dh * z
                dh_prev = dh * (1 - z)
                dz = dh * (h_t - h_prev)

                # h_t = tanh(concat_r @ W_h + b_h)
                dtanh = dh_t * (1 - h_t * h_t)
                concat_r = np.concatenate([x_t, r * h_prev], axis=1)
                dW_h += concat_r.T @ dtanh
                db_h += dtanh.sum(axis=0)
                dconcat_r = dtanh @ W_h.T
                dx_t_h = dconcat_r[:, :D]
                drh = dconcat_r[:, D:]

                # r gate: r = sigmoid(concat @ W_r + b_r)
                dr = drh * h_prev
                dsig_r = dr * r * (1 - r)
                concat = np.concatenate([x_t, h_prev], axis=1)
                dW_r += concat.T @ dsig_r
                db_r += dsig_r.sum(axis=0)
                dconcat_r = dsig_r @ W_r.T
                dx_t_r = dconcat_r[:, :D]
                dh_prev_r = dconcat_r[:, D:]

                # z gate: z = sigmoid(concat @ W_z + b_z)
                dsig_z = dz * z * (1 - z)
                dW_z += concat.T @ dsig_z
                db_z += dsig_z.sum(axis=0)
                dconcat_z = dsig_z @ W_z.T
                dx_t_z = dconcat_z[:, :D]
                dh_prev_z = dconcat_z[:, D:]

                # Accumulate dh_prev
                dh = dh_prev + dh_prev_r + dh_prev_z

                # Accumulate dx_t for embedding gradient
                dx_t = dx_t_h + dx_t_r + dx_t_z
                for b in range(B):
                    demb[x[b, step]] += dx_t[b]

            # Add L2 regularization gradients
            for p, name in zip([W_z, W_r, W_h, W_out], ['W_z','W_r','W_h','W_out']):
                p_grad = locals()['d' + name] if 'd' + name in locals() else None
            # Actually we have dW_z, dW_r, dW_h, dW_out
            dW_z += L2 * W_z
            dW_r += L2 * W_r
            dW_h += L2 * W_h
            dW_out += L2 * W_out

            grads = [demb, dW_z, dW_r, dW_h, db_z, db_r, db_h, dW_out, db_out]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    magic = 0x524E4E
    out = struct.pack("<4i", magic, d, D, H, C)
    out += emb.astype("<f4").tobytes()
    out += W_z.astype("<f4").tobytes()
    out += W_r.astype("<f4").tobytes()
    out += W_h.astype("<f4").tobytes()
    out += b_z.astype("<f4").tobytes()
    out += b_r.astype("<f4").tobytes()
    out += b_h.astype("<f4").tobytes()
    out += W_out.astype("<f4").tobytes()
    out += b_out.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-rnn inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes (context). Output record: 1 byte (class index 0..64).
 * Weights format: magic 0x524E4E, int32 d, D, H, C; then float32 arrays:
 *   emb[256][D], W_z[D+H][H], W_r[D+H][H], W_h[D+H][H],
 *   b_z[H], b_r[H], b_h[H], W_out[H][C], b_out[C]. */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x524E4E) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || D <= 0 || H <= 0) { fprintf(stderr, "bad dimensions\n"); return 3; }

    long expected = 20
        + 256L * D
        + (D + H) * 3L * H
        + 3L * H
        + H * C
        + C;
    if (nw != expected * 4) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *emb = p; p += 256 * D;
    const float *W_z = p; p += (D + H) * H;
    const float *W_r = p; p += (D + H) * H;
    const float *W_h = p; p += (D + H) * H;
    const float *b_z = p; p += H;
    const float *b_r = p; p += H;
    const float *b_h = p; p += H;
    const float *W_out = p; p += H * C;
    const float *b_out = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *concat = malloc((D + H) * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *z_gate = malloc(H * sizeof(float));
    float *r_gate = malloc(H * sizeof(float));
    float *h_tilde = malloc(H * sizeof(float));
    float *x_t = malloc(D * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            const float *e = emb + xi[step] * D;
            memcpy(x_t, e, D * sizeof(float));

            // concat = [x_t; h]
            memcpy(concat, x_t, D * sizeof(float));
            memcpy(concat + D, h, H * sizeof(float));

            // z gate
            float sum = 0.0f;
            for (int j = 0; j < H; j++) {
                sum = b_z[j];
                for (int k = 0; k < D + H; k++) sum += concat[k] * W_z[k * H + j];
                z_gate[j] = sigmoidf(sum);
            }
            // r gate
            for (int j = 0; j < H; j++) {
                sum = b_r[j];
                for (int k = 0; k < D + H; k++) sum += concat[k] * W_r[k * H + j];
                r_gate[j] = sigmoidf(sum);
            }
            // h_tilde: concat_r = [x_t; r * h]
            for (int j = 0; j < H; j++) {
                concat[D + j] = r_gate[j] * h[j];
            }
            for (int j = 0; j < H; j++) {
                sum = b_h[j];
                for (int k = 0; k < D + H; k++) sum += concat[k] * W_h[k * H + j];
                h_tilde[j] = tanhf(sum);
            }
            // h = (1 - z) * h + z * h_tilde
            for (int j = 0; j < H; j++) {
                h[j] = (1.0f - z_gate[j]) * h[j] + z_gate[j] * h_tilde[j];
            }
        }

        // Output layer
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int j = 0; j < H; j++) sum += h[j] * W_out[j * C + c];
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