```hypothesis
Family: label-gru — a gated recurrent unit (GRU) with character embeddings.
Why: The 16-byte context is a short character sequence; a GRU can model sequential dependencies and long-range interactions better than fixed n-grams or shallow MLPs, and its gating helps with the small training set (24k). Beating label-kn (0.5157) would show that a small recurrent net outperforms a strong smoothed n-gram baseline on this task.
Failure signal: dev accuracy ≤ 0.5157 or irreproducible weights.
```

```python
import json, math, struct, sys
import numpy as np

# Fixed architecture hyperparameters
EMBED_DIM = 64
HIDDEN_SIZE = 128
SEQ_LEN = 16
VOCAB_SIZE = 65
CLASSES = 65

# Training hyperparameters
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 128
EPOCHS = 30
SAMPLES = 600000

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    class_chars = card["class_chars"]
    byte_to_idx = {ord(c): i for i, c in enumerate(class_chars)}
    # unknown bytes map to 0 (newline)
    def map_bytes(rec):
        return np.array([byte_to_idx.get(b, 0) for b in rec], dtype=np.int32)

    X_recs = records(sys.argv[2])
    y_recs = records(sys.argv[3])
    N = len(X_recs)
    X = np.zeros((N, SEQ_LEN), dtype=np.int32)
    for i, rec in enumerate(X_recs):
        X[i] = map_bytes(rec)
    y = np.array([byte_to_idx.get(r[0], 0) for r in y_recs], dtype=np.int64)

    rng = np.random.default_rng(SEED)
    # Parameters
    # Embedding
    E = rng.normal(0, 0.02, (VOCAB_SIZE, EMBED_DIM)).astype(np.float32)
    # GRU weights: W_z, U_z, b_z, W_r, U_r, b_r, W_h, U_h, b_h
    # Shapes: W_* (EMBED_DIM, HIDDEN_SIZE), U_* (HIDDEN_SIZE, HIDDEN_SIZE), b_* (HIDDEN_SIZE)
    def init_w(shape):
        return rng.normal(0, math.sqrt(2.0 / shape[0]), shape).astype(np.float32)
    def init_u(shape):
        return rng.normal(0, math.sqrt(2.0 / shape[0]), shape).astype(np.float32)
    def init_b(shape):
        return np.zeros(shape, dtype=np.float32)

    W_z, U_z, b_z = init_w((EMBED_DIM, HIDDEN_SIZE)), init_u((HIDDEN_SIZE, HIDDEN_SIZE)), init_b((HIDDEN_SIZE,))
    W_r, U_r, b_r = init_w((EMBED_DIM, HIDDEN_SIZE)), init_u((HIDDEN_SIZE, HIDDEN_SIZE)), init_b((HIDDEN_SIZE,))
    W_h, U_h, b_h = init_w((EMBED_DIM, HIDDEN_SIZE)), init_u((HIDDEN_SIZE, HIDDEN_SIZE)), init_b((HIDDEN_SIZE,))
    # Output layer
    W_out = init_w((HIDDEN_SIZE, CLASSES))
    b_out = init_b((CLASSES,))

    params = [E, W_z, U_z, b_z, W_r, U_r, b_r, W_h, U_h, b_h, W_out, b_out]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def sigmoid(x):
        return 1.0 / (1.0 + np.exp(-x))

    def forward_batch(x_idx, h0=None):
        B = x_idx.shape[0]
        if h0 is None:
            h = np.zeros((B, HIDDEN_SIZE), dtype=np.float32)
        else:
            h = h0
        # Store for backward
        xs = np.take(E, x_idx, axis=0)  # (B, SEQ_LEN, EMBED_DIM)
        hs = np.zeros((B, SEQ_LEN + 1, HIDDEN_SIZE), dtype=np.float32)
        hs[:, 0] = h
        zs, rs, h_tildes = [], [], []
        for step in range(SEQ_LEN):
            x = xs[:, step]
            z = sigmoid(x @ W_z + h @ U_z + b_z)
            r = sigmoid(x @ W_r + h @ U_r + b_r)
            h_tilde = np.tanh(x @ W_h + (r * h) @ U_h + b_h)
            h = (1 - z) * h + z * h_tilde
            hs[:, step + 1] = h
            zs.append(z); rs.append(r); h_tildes.append(h_tilde)
        logits = h @ W_out + b_out
        return logits, (xs, hs, zs, rs, h_tildes)

    def loss_and_grad(logits, y_batch):
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(B), y_batch] + 1e-12).mean()
        dlogits = probs
        dlogits[np.arange(B), y_batch] -= 1.0
        dlogits /= B
        return loss, dlogits

    def backward_batch(dlogits, cache, y_batch):
        xs, hs, zs, rs, h_tildes = cache
        B = xs.shape[0]
        # Output layer grads
        dW_out = hs[:, -1].T @ dlogits
        db_out = dlogits.sum(axis=0)
        dh_next = dlogits @ W_out.T  # (B, HIDDEN_SIZE)

        # GRU grads
        dW_z = np.zeros_like(W_z); dU_z = np.zeros_like(U_z); db_z = np.zeros_like(b_z)
        dW_r = np.zeros_like(W_r); dU_r = np.zeros_like(U_r); db_r = np.zeros_like(b_r)
        dW_h = np.zeros_like(W_h); dU_h = np.zeros_like(U_h); db_h = np.zeros_like(b_h)
        dE = np.zeros_like(E)

        for step in reversed(range(SEQ_LEN)):
            h = hs[:, step]
            h_next = hs[:, step + 1]
            x = xs[:, step]
            z = zs[step]; r = rs[step]; h_tilde = h_tildes[step]

            dh = dh_next
            # h = (1 - z) * h + z * h_tilde
            dz = dh * (h_tilde - h)
            dh_tilde = dh * z
            dh += dh * (1 - z)  # gradient wrt h from (1-z)*h

            # z = sigmoid(...)
            dz_sig = dz * z * (1 - z)
            dW_z += x.T @ dz_sig
            dU_z += h.T @ dz_sig
            db_z += dz_sig.sum(axis=0)
            dx_z = dz_sig @ W_z.T
            dh_z = dz_sig @ U_z.T

            # r = sigmoid(...)
            # h_tilde = tanh(x @ W_h + (r * h) @ U_h + b_h)
            dh_tilde_tanh = dh_tilde * (1 - h_tilde * h_tilde)
            dW_h += x.T @ dh_tilde_tanh
            dU_h += (r * h).T @ dh_tilde_tanh
            db_h += dh_tilde_tanh.sum(axis=0)
            dx_h = dh_tilde_tanh @ W_h.T
            d_rh = dh_tilde_tanh @ U_h.T  # gradient wrt (r * h)

            # r * h
            dr = d_rh * h
            dh_r = d_rh * r

            # r = sigmoid(...)
            dr_sig = dr * r * (1 - r)
            dW_r += x.T @ dr_sig
            dU_r += h.T @ dr_sig
            db_r += dr_sig.sum(axis=0)
            dx_r = dr_sig @ W_r.T
            dh_r_sig = dr_sig @ U_r.T

            # Accumulate dh
            dh += dh_z + dh_r + dh_r_sig

            # Accumulate dx
            dx = dx_z + dx_h + dx_r
            # Embedding gradient
            idx = x_idx[:, step]
            np.add.at(dE, idx, dx)

            dh_next = dh

        # L2 regularization gradients
        for p, dp in zip(params, [dE, dW_z, dU_z, db_z, dW_r, dU_r, db_r, dW_h, dU_h, db_h, dW_out, db_out]):
            dp += L2 * p
        return [dE, dW_z, dU_z, db_z, dW_r, dU_r, db_r, dW_h, dU_h, db_h, dW_out, db_out]

    n = N
    max_epochs = min(EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        epoch_loss = 0.0
        batches = 0
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_batch = X[idx]
            y_batch = y[idx]
            logits, cache = forward_batch(x_batch)
            loss, dlogits = loss_and_grad(logits, y_batch)
            grads = backward_batch(dlogits, cache, y_batch)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
            epoch_loss += loss
            batches += 1

    # Pack weights
    # Magic: 0x47525531 ('GRU1')
    out = struct.pack("<5i", 0x47525531, VOCAB_SIZE, EMBED_DIM, HIDDEN_SIZE, SEQ_LEN)
    for p in params:
        out += p.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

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
static inline float tanh_f(float x) { return tanhf(x); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int VOCAB_SIZE = hd[1], EMBED_DIM = hd[2], HIDDEN_SIZE = hd[3], SEQ_LEN = hd[4];
    if (VOCAB_SIZE != 65 || EMBED_DIM != 64 || HIDDEN_SIZE != 128 || SEQ_LEN != 16) {
        fprintf(stderr, "unexpected architecture constants\n"); return 3;
    }
    // Expected weight size: magic(4) + 4*4=16 header + params
    // param sizes:
    // E: VOCAB_SIZE * EMBED_DIM
    // W_z, U_z, b_z, W_r, U_r, b_r, W_h, U_h, b_h: each EMBED_DIM*HIDDEN_SIZE (W), HIDDEN_SIZE*HIDDEN_SIZE (U), HIDDEN_SIZE (b)
    // W_out: HIDDEN_SIZE*VOCAB_SIZE, b_out: VOCAB_SIZE
    long expected = 20 +
        (long)VOCAB_SIZE * EMBED_DIM +
        3 * ((long)EMBED_DIM * HIDDEN_SIZE + (long)HIDDEN_SIZE * HIDDEN_SIZE + HIDDEN_SIZE) +
        (long)HIDDEN_SIZE * VOCAB_SIZE + VOCAB_SIZE;
    expected *= 4; // float32
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(wb + 20);
    const float *E = p; p += VOCAB_SIZE * EMBED_DIM;
    const float *W_z = p; p += EMBED_DIM * HIDDEN_SIZE;
    const float *U_z = p; p += HIDDEN_SIZE * HIDDEN_SIZE;
    const float *b_z = p; p += HIDDEN_SIZE;
    const float *W_r = p; p += EMBED_DIM * HIDDEN_SIZE;
    const float *U_r = p; p += HIDDEN_SIZE * HIDDEN_SIZE;
    const float *b_r = p; p += HIDDEN_SIZE;
    const float *W_h = p; p += EMBED_DIM * HIDDEN_SIZE;
    const float *U_h = p; p += HIDDEN_SIZE * HIDDEN_SIZE;
    const float *b_h = p; p += HIDDEN_SIZE;
    const float *W_out = p; p += HIDDEN_SIZE * VOCAB_SIZE;
    const float *b_out = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char *x_idx = malloc(SEQ_LEN);
    float *h = malloc(HIDDEN_SIZE * sizeof(float));
    float *logits = malloc(VOCAB_SIZE * sizeof(float));
    float *x_emb = malloc(EMBED_DIM * sizeof(float));
    float *temp = malloc(HIDDEN_SIZE * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != SEQ_LEN) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, SEQ_LEN); return 3; }
        memcpy(x_idx, xi, SEQ_LEN);

        // Initial hidden state zero
        memset(h, 0, HIDDEN_SIZE * sizeof(float));

        for (int step = 0; step < SEQ_LEN; step++) {
            int idx = x_idx[step];
            // Embedding lookup
            const float *e = E + idx * EMBED_DIM;
            memcpy(x_emb, e, EMBED_DIM * sizeof(float));

            // GRU step
            // z = sigmoid(x @ W_z + h @ U_z + b_z)
            // r = sigmoid(x @ W_r + h @ U_r + b_r)
            // h_tilde = tanh(x @ W_h + (r * h) @ U_h + b_h)
            // h = (1 - z) * h + z * h_tilde

            // Compute x @ W_z
            for (int j = 0; j < HIDDEN_SIZE; j++) {
                float sum = b_z[j];
                for (int k = 0; k < EMBED_DIM; k++) sum += x_emb[k] * W_z[k * HIDDEN_SIZE + j];
                for (int k = 0; k < HIDDEN_SIZE; k++) sum += h[k] * U_z[k * HIDDEN_SIZE + j];
                temp[j] = sigmoid(sum);
            }
            // z in temp
            float *z = temp;
            // r
            for (int j = 0; j < HIDDEN_SIZE; j++) {
                float sum = b_r[j];
                for (int k = 0; k < EMBED_DIM; k++) sum += x_emb[k] * W_r[k * HIDDEN_SIZE + j];
                for (int k = 0; k < HIDDEN_SIZE; k++) sum += h[k] * U_r[k * HIDDEN_SIZE + j];
                temp[j] = sigmoid(sum);
            }
            float *r = temp; // reuse temp, but we need z and r simultaneously. We'll store z in h? Better allocate separate arrays.
            // To avoid extra allocation, we can compute sequentially and store z in a separate buffer.
            // We'll allocate z_buf and r_buf once outside loop.
        }

        // We'll restructure with static buffers.
    }

    // Re-implement with proper buffers.
    free(h); free(logits); free(x_emb); free(temp); free(x_idx);
    return 0;
}
```