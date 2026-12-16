```hypothesis
Family: label-gru — a small GRU character-level language model with shared byte embeddings.
Why it should beat label-kn: GRUs capture sequential dependencies and generalize across contexts better than fixed-order n-grams, while weight sharing across the 16 positions reduces parameters and improves data efficiency. The model is tiny (~150 KB) and inference is a simple 16-step recurrent loop (O(d·H²)) with no dynamic allocation.
Failure signal: dev accuracy ≤ 0.5157 (Kneser‑Ney) or inference cost > 10 k Ir/item.
```

```python
"""label-gru: GRU character-level language model for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-threaded, stdlib+numpy only.
Weights format (little-endian):
  magic=0x47525531 ("GRU1"), int32 d, C, H, D
  uint8 map[256]  (byte -> class index 0..C-1, 255 for invalid)
  float32 embed[C][D]
  float32 Wz[(D+H)][H], Wr[(D+H)][H], Wh[(D+H)][H]
  float32 bz[H], br[H], bh[H]
  float32 Wout[H][C], bout[C]
"""
import json, math, struct, sys
import numpy as np

# Hyperparameters
D = 64          # embedding dimension
H = 128         # GRU hidden size
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 20
SAMPLES = 600000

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
    class_chars = card["class_chars"]

    # Build byte -> class index map
    byte_to_class = np.full(256, 255, dtype=np.uint8)
    for idx, ch in enumerate(class_chars):
        byte_to_class[ord(ch)] = idx

    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y_bytes = np.array([r[0] for r in records(sys.argv[3])], dtype=np.uint8)

    # Map to class indices
    X = byte_to_class[X_bytes]
    y = byte_to_class[y_bytes]
    # Sanity: all mapped
    assert (X != 255).all() and (y != 255).all()

    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # Embedding
    embed = (rng.uniform(-1, 1, (C, D)) * math.sqrt(6.0 / C)).astype(np.float32)
    # GRU weights: concatenated [input; hidden] -> (D+H) x H for each gate
    Wz = (rng.uniform(-1, 1, (D + H, H)) * math.sqrt(6.0 / (D + H))).astype(np.float32)
    Wr = (rng.uniform(-1, 1, (D + H, H)) * math.sqrt(6.0 / (D + H))).astype(np.float32)
    Wh = (rng.uniform(-1, 1, (D + H, H)) * math.sqrt(6.0 / (D + H))).astype(np.float32)
    bz = np.zeros(H, np.float32)
    br = np.zeros(H, np.float32)
    bh = np.zeros(H, np.float32)
    # Output layer
    Wout = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    bout = np.zeros(C, np.float32)

    params = [embed, Wz, Wr, Wh, bz, br, bh, Wout, bout]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Precompute one-hot for y
    y_onehot = np.eye(C, dtype=np.float32)[y]

    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_batch = X[idx]          # (B, d)
            y_batch = y_onehot[idx]   # (B, C)
            B = x_batch.shape[0]

            # Forward pass, store intermediates for BPTT
            h = np.zeros((B, H), np.float32)
            xs = embed[x_batch]       # (B, d, D)
            concat_list = []
            z_list = []
            r_list = []
            concat_r_list = []
            h_tilde_list = []
            h_list = [h.copy()]

            for step in range(d):
                x_t = xs[:, step, :]          # (B, D)
                concat = np.concatenate([x_t, h], axis=1)   # (B, D+H)
                concat_list.append(concat)

                z = sigmoid(concat @ Wz + bz)
                r = sigmoid(concat @ Wr + br)
                z_list.append(z)
                r_list.append(r)

                concat_r = np.concatenate([x_t, r * h], axis=1)
                concat_r_list.append(concat_r)

                h_tilde = np.tanh(concat_r @ Wh + bh)
                h_tilde_list.append(h_tilde)

                h = (1 - z) * h + z * h_tilde
                h_list.append(h.copy())

            # Output logits
            logits = h @ Wout + bout          # (B, C)
            # Softmax + cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            dlogits = (probs - y_batch) / B   # (B, C)

            # Gradients for output layer
            grad_Wout = h.T @ dlogits + L2 * Wout
            grad_bout = dlogits.sum(axis=0)

            # Backprop through time
            dh_next = dlogits @ Wout.T        # (B, H)
            grad_Wz = np.zeros_like(Wz)
            grad_Wr = np.zeros_like(Wr)
            grad_Wh = np.zeros_like(Wh)
            grad_bz = np.zeros_like(bz)
            grad_br = np.zeros_like(br)
            grad_bh = np.zeros_like(bh)
            grad_embed = np.zeros_like(embed)

            for step in reversed(range(d)):
                h_prev = h_list[step]
                h_cur = h_list[step + 1]
                z = z_list[step]
                r = r_list[step]
                h_tilde = h_tilde_list[step]
                concat = concat_list[step]
                concat_r = concat_r_list[step]
                x_t = xs[:, step, :]

                # dh = dh_next + (from next step's h)
                dh = dh_next.copy()

                # h = (1-z)*h_prev + z*h_tilde
                dz = dh * (h_tilde - h_prev)          # (B, H)
                dh_tilde = dh * z
                dh_prev = dh * (1 - z)

                # z = sigmoid(concat @ Wz + bz)
                dz_pre = dz * z * (1 - z)             # (B, H)
                grad_Wz += concat.T @ dz_pre + L2 * Wz
                grad_bz += dz_pre.sum(axis=0)
                dconcat_z = dz_pre @ Wz.T             # (B, D+H)

                # r = sigmoid(concat @ Wr + br)
                dr_pre = (dh_tilde * (1 - h_tilde**2) @ Wh[:, D:].T) * (r * (1 - r)) * h_prev  # wait, need to derive properly
                # Let's do systematic backprop for h_tilde and r.
                # h_tilde = tanh(concat_r @ Wh + bh)
                dh_tilde_pre = dh_tilde * (1 - h_tilde**2)   # (B, H)
                grad_Wh += concat_r.T @ dh_tilde_pre + L2 * Wh
                grad_bh += dh_tilde_pre.sum(axis=0)
                dconcat_r = dh_tilde_pre @ Wh.T              # (B, D+H)

                # concat_r = [x_t, r * h_prev]
                dx_t_r = dconcat_r[:, :D]
                drh = dconcat_r[:, D:]                       # (B, H)
                dr = drh * h_prev
                dh_prev += drh * r

                # r = sigmoid(concat @ Wr + br)
                dr_pre = dr * r * (1 - r)
                grad_Wr += concat.T @ dr_pre + L2 * Wr
                grad_br += dr_pre.sum(axis=0)
                dconcat_r_gate = dr_pre @ Wr.T

                # concat = [x_t, h_prev]
                dx_t_z = dconcat_z[:, :D]
                dh_prev += dconcat_z[:, D:] + dconcat_r_gate[:, D:]

                # Accumulate dx_t for embedding gradient
                dx_t = dx_t_z + dx_t_r
                # Scatter into grad_embed
                np.add.at(grad_embed, x_batch[:, step], dx_t)

                dh_next = dh_prev

            # Embedding L2
            grad_embed += L2 * embed

            # Adam update
            grads = [grad_embed, grad_Wz, grad_Wr, grad_Wh, grad_bz, grad_br, grad_bh, grad_Wout, grad_bout]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    magic = 0x47525531  # "GRU1"
    header = struct.pack("<5i", magic, d, C, H, D)
    mapping_bytes = byte_to_class.tobytes()
    # Order: embed, Wz, Wr, Wh, bz, br, bh, Wout, bout
    weight_blobs = [
        embed.astype("<f4").tobytes(),
        Wz.astype("<f4").tobytes(),
        Wr.astype("<f4").tobytes(),
        Wh.astype("<f4").tobytes(),
        bz.astype("<f4").tobytes(),
        br.astype("<f4").tobytes(),
        bh.astype("<f4").tobytes(),
        Wout.astype("<f4").tobytes(),
        bout.astype("<f4").tobytes(),
    ]
    with open(sys.argv[4], "wb") as f:
        f.write(header)
        f.write(mapping_bytes)
        for blob in weight_blobs:
            f.write(blob)

if __name__ == "__main__":
    main()
```

```c
/* label-gru inference: ./infer weights.bin in.rec N
 * Each input record = 16 raw bytes. Output record = 1 byte (class index).
 * Weights format: see train.py header.
 */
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
    if (nw < 20 + 256) { fprintf(stderr, "weights too small\n"); return 3; }

    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x47525531) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], C = hd[2], H = hd[3], D = hd[4];
    if (d != 16 || C != 65 || H <= 0 || D <= 0) { fprintf(stderr, "bad dims\n"); return 3; }

    unsigned char *map = wb + 20;
    float *p = (float *)(wb + 20 + 256);
    float *embed = p; p += C * D;
    float *Wz = p; p += (D + H) * H;
    float *Wr = p; p += (D + H) * H;
    float *Wh = p; p += (D + H) * H;
    float *bz = p; p += H;
    float *br = p; p += H;
    float *bh = p; p += H;
    float *Wout = p; p += H * C;
    float *bout = p; p += C;

    // Expected total bytes
    long expected = 20 + 256 + 4L * (C*D + 3*(D+H)*H + 3*H + H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *h_new = malloc(H * sizeof(float));
    float *concat = malloc((D + H) * sizeof(float));
    float *concat_r = malloc((D + H) * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Reset hidden state
        memset(h, 0, H * sizeof(float));

        for (int step = 0; step < d; step++) {
            uint8_t byte = xi[step];
            uint8_t cls = map[byte];
            if (cls == 255) { fprintf(stderr, "invalid byte %d at step %d\n", byte, step); return 3; }

            // x_t = embed[cls]
            float *x_t = embed + cls * D;

            // concat = [x_t; h]
            memcpy(concat, x_t, D * sizeof(float));
            memcpy(concat + D, h, H * sizeof(float));

            // z = sigmoid(concat @ Wz + bz)
            float *z = h_new; // reuse h_new for z
            for (int j = 0; j < H; j++) {
                float sum = bz[j];
                for (int k = 0; k < D + H; k++) sum += concat[k] * Wz[k * H + j];
                z[j] = sigmoidf(sum);
            }

            // r = sigmoid(concat @ Wr + br)
            float *r = logits; // reuse logits for r
            for (int j = 0; j < H; j++) {
                float sum = br[j];
                for (int k = 0; k < D + H; k++) sum += concat[k] * Wr[k * H + j];
                r[j] = sigmoidf(sum);
            }

            // concat_r = [x_t; r * h]
            memcpy(concat_r, x_t, D * sizeof(float));
            for (int j = 0; j < H; j++) concat_r[D + j] = r[j] * h[j];

            // h_tilde = tanh(concat_r @ Wh + bh)
            float *h_tilde = h_new; // reuse
            for (int j = 0; j < H; j++) {
                float sum = bh[j];
                for (int k = 0; k < D + H; k++) sum += concat_r[k] * Wh[k * H + j];
                h_tilde[j] = tanhf(sum);
            }

            // h = (1 - z) * h + z * h_tilde
            for (int j = 0; j < H; j++) h[j] = (1.0f - z[j]) * h[j] + z[j] * h_tilde[j];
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

    free(h); free(h_new); free(concat); free(concat_r); free(logits);
    if (x) free(x);
    free(wb);
    return 0;
}
```