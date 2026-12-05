```hypothesis
A small GRU language model with learned byte embeddings (embed_dim=64, hidden_size=128) processes the 16-byte context sequentially, capturing longer-range dependencies than fixed n-gram counts. With Adam optimization and sufficient capacity, it should surpass the interpolated Kneser-Ney baseline (0.5157 dev accuracy). If dev accuracy stays below 0.50, the model fails to beat the n-gram baseline.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
EMBED_DIM = 64
HIDDEN_SIZE = 128
BATCH_SIZE = 64
LR = 1e-3
EPOCHS = 60
L2 = 1e-5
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
    class_chars = card["class_chars"]
    vocab_size = len(class_chars)  # 65
    context_len = card["input"]["bytes"]  # 16

    # Build byte -> class index mapping
    byte_to_class = {ord(c): i for i, c in enumerate(class_chars)}
    # Default unknown -> 0 (should not occur in clean data)
    mapping = np.zeros(256, dtype=np.uint8)
    for b, idx in byte_to_class.items():
        mapping[b] = idx

    # Load data
    X_bytes = records(sys.argv[2])  # list of 16-byte sequences
    y_bytes = records(sys.argv[3])  # list of 1-byte targets

    N = len(X_bytes)
    X = np.zeros((N, context_len), dtype=np.int32)
    y = np.zeros(N, dtype=np.int64)
    for i, seq in enumerate(X_bytes):
        for j, b in enumerate(seq):
            X[i, j] = mapping[b]
    for i, seq in enumerate(y_bytes):
        y[i] = mapping[seq[0]]

    # Initialize parameters
    rng = np.random.default_rng(SEED)
    def xavier_uniform(shape, fan_in):
        limit = math.sqrt(6.0 / fan_in)
        return (rng.uniform(-limit, limit, shape)).astype(np.float32)

    embed = xavier_uniform((vocab_size, EMBED_DIM), vocab_size)
    # GRU gates: z, r, h
    W_z = xavier_uniform((EMBED_DIM + HIDDEN_SIZE, HIDDEN_SIZE), EMBED_DIM + HIDDEN_SIZE)
    b_z = np.zeros(HIDDEN_SIZE, np.float32)
    W_r = xavier_uniform((EMBED_DIM + HIDDEN_SIZE, HIDDEN_SIZE), EMBED_DIM + HIDDEN_SIZE)
    b_r = np.zeros(HIDDEN_SIZE, np.float32)
    W_h = xavier_uniform((EMBED_DIM + HIDDEN_SIZE, HIDDEN_SIZE), EMBED_DIM + HIDDEN_SIZE)
    b_h = np.zeros(HIDDEN_SIZE, np.float32)
    W_out = xavier_uniform((HIDDEN_SIZE, vocab_size), HIDDEN_SIZE)
    b_out = np.zeros(vocab_size, np.float32)

    params = [embed, W_z, b_z, W_r, b_r, W_h, b_h, W_out, b_out]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    # Training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        epoch_loss = 0.0
        batches = 0
        for start in range(0, N, BATCH_SIZE):
            idx = order[start:start + BATCH_SIZE]
            x_batch = X[idx]          # (B, 16)
            y_batch = y[idx]          # (B,)
            B = x_batch.shape[0]

            # Forward pass with caching
            h = np.zeros((B, HIDDEN_SIZE), np.float32)
            h_list = []
            z_list = []
            r_list = []
            h_tilde_list = []
            x_emb_list = []
            concat_list = []
            concat_r_list = []

            for step in range(context_len):
                x_idx = x_batch[:, step]
                x_emb = embed[x_idx]                     # (B, E)
                x_emb_list.append(x_emb)
                concat = np.concatenate([x_emb, h], axis=1)
                concat_list.append(concat)
                z = sigmoid(concat @ W_z + b_z)
                r = sigmoid(concat @ W_r + b_r)
                concat_r = np.concatenate([x_emb, r * h], axis=1)
                concat_r_list.append(concat_r)
                h_tilde = np.tanh(concat_r @ W_h + b_h)
                h = (1 - z) * h + z * h_tilde
                h_list.append(h.copy())
                z_list.append(z)
                r_list.append(r)
                h_tilde_list.append(h_tilde)

            # Output logits
            logits = h @ W_out + b_out                   # (B, V)
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            loss = -np.log(probs[np.arange(B), y_batch] + 1e-12).mean()
            l2_loss = L2 * sum((p * p).sum() for p in params)
            epoch_loss += loss + l2_loss
            batches += 1

            # Backward pass
            dlogits = probs.copy()
            dlogits[np.arange(B), y_batch] -= 1.0
            dlogits /= B

            # Output projection gradients
            dW_out = h.T @ dlogits
            db_out = dlogits.sum(axis=0)
            dh = dlogits @ W_out.T                        # (B, H)

            # Initialize parameter gradients
            grads = [np.zeros_like(p) for p in params]
            grads[7] = dW_out + 2 * L2 * W_out
            grads[8] = db_out + 2 * L2 * b_out

            dembed = grads[0]
            dW_z, db_z = grads[1], grads[2]
            dW_r, db_r = grads[3], grads[4]
            dW_h, db_h = grads[5], grads[6]

            dh_next = np.zeros((B, HIDDEN_SIZE), np.float32)
            for step in reversed(range(context_len)):
                h_t = h_list[step]
                z_t = z_list[step]
                r_t = r_list[step]
                h_tilde_t = h_tilde_list[step]
                x_emb_t = x_emb_list[step]
                h_prev = h_list[step - 1] if step > 0 else np.zeros((B, HIDDEN_SIZE), np.float32)
                concat = concat_list[step]
                concat_r = concat_r_list[step]

                dh_total = dh + dh_next

                # h = (1-z)*h_prev + z*h_tilde
                dh_prev = (1 - z_t) * dh_total
                dz = (h_tilde_t - h_prev) * dh_total
                dh_tilde = z_t * dh_total

                # z = sigmoid(concat @ W_z + b_z)
                dz_pre = dz * z_t * (1 - z_t)
                dW_z += concat.T @ dz_pre
                db_z += dz_pre.sum(axis=0)
                dconcat_z = dz_pre @ W_z.T
                dx_emb_z = dconcat_z[:, :EMBED_DIM]
                dh_prev_z = dconcat_z[:, EMBED_DIM:]

                # h_tilde = tanh(concat_r @ W_h + b_h)
                dh_tilde_pre = dh_tilde * (1 - h_tilde_t ** 2)
                dW_h += concat_r.T @ dh_tilde_pre
                db_h += dh_tilde_pre.sum(axis=0)
                dconcat_r = dh_tilde_pre @ W_h.T
                dx_emb_r = dconcat_r[:, :EMBED_DIM]
                d_rh_prev = dconcat_r[:, EMBED_DIM:]

                # r = sigmoid(concat @ W_r + b_r)
                dr = h_prev * d_rh_prev
                dr_pre = dr * r_t * (1 - r_t)
                dW_r += concat.T @ dr_pre
                db_r += dr_pre.sum(axis=0)
                dconcat_r = dr_pre @ W_r.T
                dx_emb_r2 = dconcat_r[:, :EMBED_DIM]
                dh_prev_r = dconcat_r[:, EMBED_DIM:]

                # Gradient from r * h_prev wrt h_prev
                dh_prev_r2 = r_t * d_rh_prev

                dx_emb = dx_emb_z + dx_emb_r + dx_emb_r2
                dh_prev_total = dh_prev + dh_prev_z + dh_prev_r + dh_prev_r2

                # Scatter embedding gradients
                idx_t = x_batch[:, step]
                np.add.at(dembed, idx_t, dx_emb)

                dh_next = dh_prev_total

            # Add L2 to GRU param gradients (already added for output)
            dW_z += 2 * L2 * W_z; db_z += 2 * L2 * b_z
            dW_r += 2 * L2 * W_r; db_r += 2 * L2 * b_r
            dW_h += 2 * L2 * W_h; db_h += 2 * L2 * b_h
            dembed += 2 * L2 * embed

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

        # Optional: print progress
        # print(f"Epoch {epoch+1}/{EPOCHS}, loss: {epoch_loss/batches:.4f}", file=sys.stderr)

    # Write weights.bin
    with open(sys.argv[4], "wb") as f:
        # Header: magic, version, vocab_size, embed_dim, hidden_size, context_len
        f.write(struct.pack("<6I", 0x47525531, 1, vocab_size, EMBED_DIM, HIDDEN_SIZE, context_len))
        # Mapping table (256 bytes)
        f.write(mapping.tobytes())
        # Float32 arrays in order
        for arr in [embed, W_z, b_z, W_r, b_r, W_h, b_h, W_out, b_out]:
            f.write(arr.astype("<f4").tobytes())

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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static inline float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float tanhf_fast(float x) { return tanhf(x); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    uint32_t *hdr = (uint32_t *)wb;
    if (nw < 24 || hdr[0] != 0x47525531) { fprintf(stderr, "bad weights magic\n"); return 3; }
    uint32_t version = hdr[1];
    if (version != 1) { fprintf(stderr, "unsupported version\n"); return 3; }
    int vocab_size = hdr[2];
    int embed_dim = hdr[3];
    int hidden_size = hdr[4];
    int context_len = hdr[5];
    if (vocab_size != 65 || context_len != 16) { fprintf(stderr, "unexpected dims\n"); return 3; }

    unsigned char *mapping = wb + 24;
    const float *p = (const float *)(wb + 24 + 256);

    const float *embed = p; p += vocab_size * embed_dim;
    const float *W_z = p; p += (embed_dim + hidden_size) * hidden_size;
    const float *b_z = p; p += hidden_size;
    const float *W_r = p; p += (embed_dim + hidden_size) * hidden_size;
    const float *b_r = p; p += hidden_size;
    const float *W_h = p; p += (embed_dim + hidden_size) * hidden_size;
    const float *b_h = p; p += hidden_size;
    const float *W_out = p; p += hidden_size * vocab_size;
    const float *b_out = p; p += vocab_size;

    long expected = 24 + 256 + 4L * (vocab_size * embed_dim
        + 3L * (embed_dim + hidden_size) * hidden_size
        + 3L * hidden_size
        + hidden_size * vocab_size + vocab_size);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(hidden_size, sizeof(float));
    float *concat = malloc((embed_dim + hidden_size) * sizeof(float));
    float *concat_r = malloc((embed_dim + hidden_size) * sizeof(float));
    float *logits = malloc(vocab_size * sizeof(float));
    float *z = malloc(hidden_size * sizeof(float));
    float *r = malloc(hidden_size * sizeof(float));
    float *h_tilde = malloc(hidden_size * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != context_len) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, context_len); return 3; }

        memset(h, 0, hidden_size * sizeof(float));
        for (int step = 0; step < context_len; step++) {
            int idx = mapping[xi[step]];
            const float *emb = embed + idx * embed_dim;

            // concat = [emb, h]
            memcpy(concat, emb, embed_dim * sizeof(float));
            memcpy(concat + embed_dim, h, hidden_size * sizeof(float));

            // z = sigmoid(concat @ W_z + b_z)
            for (int u = 0; u < hidden_size; u++) {
                float sum = b_z[u];
                for (int v = 0; v < embed_dim + hidden_size; v++)
                    sum += concat[v] * W_z[v * hidden_size + u];
                z[u] = sigmoidf(sum);
            }

            // r = sigmoid(concat @ W_r + b_r)
            for (int u = 0; u < hidden_size; u++) {
                float sum = b_r[u];
                for (int v = 0; v < embed_dim + hidden_size; v++)
                    sum += concat[v] * W_r[v * hidden_size + u];
                r[u] = sigmoidf(sum);
            }

            // concat_r = [emb, r * h]
            memcpy(concat_r, emb, embed_dim * sizeof(float));
            for (int u = 0; u < hidden_size; u++)
                concat_r[embed_dim + u] = r[u] * h[u];

            // h_tilde = tanh(concat_r @ W_h + b_h)
            for (int u = 0; u < hidden_size; u++) {
                float sum = b_h[u];
                for (int v = 0; v < embed_dim + hidden_size; v++)
                    sum += concat_r[v] * W_h[v * hidden_size + u];
                h_tilde[u] = tanhf_fast(sum);
            }

            // h = (1-z)*h + z*h_tilde
            for (int u = 0; u < hidden_size; u++)
                h[u] = (1.0f - z[u]) * h[u] + z[u] * h_tilde[u];
        }

        // logits = h @ W_out + b_out
        for (int c = 0; c < vocab_size; c++) {
            float sum = b_out[c];
            for (int u = 0; u < hidden_size; u++)
                sum += h[u] * W_out[u * vocab_size + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < vocab_size; c++)
            if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(h); free(concat); free(concat_r); free(logits);
    free(z); free(r); free(h_tilde);
    if (x) free(x);
    free(wb);
    return 0;
}
```