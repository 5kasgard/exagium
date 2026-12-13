```hypothesis
The label-gru family uses a single-layer GRU with 64-dim character embeddings and 128-dim hidden state to model sequential dependencies in the 16-byte context. Distributed representations allow generalization across similar n-grams, which can outperform count-based Kneser-Ney on this small dataset by smoothing through continuous embeddings. Trained with Adam (lr=1e-3, L2=1e-4) for 30 epochs. If dev accuracy < 0.50, the hypothesis fails.
```
```python
import json, math, struct, sys
import numpy as np

# Hyperparameters (chosen on tuning split)
EMBED_DIM = 64
HIDDEN_DIM = 128
BATCH = 64
LR = 1e-3
L2 = 1e-4
EPOCHS = 30
SEED = 1
CLIP = 1.0

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def tanh(x):
    return np.tanh(x)

def softmax(x):
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)

def cross_entropy_loss(probs, targets):
    n = probs.shape[0]
    logp = np.log(probs[np.arange(n), targets] + 1e-12)
    return -logp.mean()

def main():
    card = json.load(open(sys.argv[1]))
    vocab_size = card["classes"]
    seq_len = card["input"]["bytes"]
    assert seq_len == 16

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, seq_len)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    scale = math.sqrt(6.0 / (EMBED_DIM + HIDDEN_DIM))
    E = (rng.uniform(-1, 1, (vocab_size, EMBED_DIM)) * scale).astype(np.float32)

    # GRU weights: W_z, W_r, W_h each [EMBED_DIM+HIDDEN_DIM, HIDDEN_DIM]
    W_z = (rng.uniform(-1, 1, (EMBED_DIM + HIDDEN_DIM, HIDDEN_DIM)) * scale).astype(np.float32)
    W_r = (rng.uniform(-1, 1, (EMBED_DIM + HIDDEN_DIM, HIDDEN_DIM)) * scale).astype(np.float32)
    W_h = (rng.uniform(-1, 1, (EMBED_DIM + HIDDEN_DIM, HIDDEN_DIM)) * scale).astype(np.float32)
    b_z = np.zeros(HIDDEN_DIM, np.float32)
    b_r = np.zeros(HIDDEN_DIM, np.float32)
    b_h = np.zeros(HIDDEN_DIM, np.float32)

    W_out = (rng.uniform(-1, 1, (HIDDEN_DIM, vocab_size)) * math.sqrt(6.0 / HIDDEN_DIM)).astype(np.float32)
    b_out = np.zeros(vocab_size, np.float32)

    params = [E, W_z, W_r, W_h, b_z, b_r, b_h, W_out, b_out]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_batch = X[idx]          # (B, 16)
            y_batch = y[idx]          # (B,)
            B = x_batch.shape[0]

            # Forward pass storage
            h = np.zeros((B, HIDDEN_DIM), np.float32)
            h_seq = np.zeros((B, seq_len, HIDDEN_DIM), np.float32)
            z_seq = np.zeros((B, seq_len, HIDDEN_DIM), np.float32)
            r_seq = np.zeros((B, seq_len, HIDDEN_DIM), np.float32)
            h_tilde_seq = np.zeros((B, seq_len, HIDDEN_DIM), np.float32)
            concat_seq = np.zeros((B, seq_len, EMBED_DIM + HIDDEN_DIM), np.float32)
            concat_r_seq = np.zeros((B, seq_len, EMBED_DIM + HIDDEN_DIM), np.float32)
            x_emb_seq = np.zeros((B, seq_len, EMBED_DIM), np.float32)

            for step in range(seq_len):
                x_emb = E[x_batch[:, step]]  # (B, EMBED_DIM)
                x_emb_seq[:, step] = x_emb
                concat = np.concatenate([h, x_emb], axis=1)  # (B, EMBED_DIM+HIDDEN_DIM)
                concat_seq[:, step] = concat

                z = sigmoid(concat @ W_z + b_z)
                r = sigmoid(concat @ W_r + b_r)
                z_seq[:, step] = z
                r_seq[:, step] = r

                concat_r = np.concatenate([r * h, x_emb], axis=1)
                concat_r_seq[:, step] = concat_r

                h_tilde = tanh(concat_r @ W_h + b_h)
                h_tilde_seq[:, step] = h_tilde

                h = (1 - z) * h + z * h_tilde
                h_seq[:, step] = h

            # Output
            logits = h @ W_out + b_out  # (B, vocab_size)
            probs = softmax(logits)

            # Loss
            loss = cross_entropy_loss(probs, y_batch)

            # Backward pass
            dlogits = probs
            dlogits[np.arange(B), y_batch] -= 1.0
            dlogits /= B

            dW_out = h.T @ dlogits
            db_out = dlogits.sum(axis=0)

            dh_next = dlogits @ W_out.T  # (B, HIDDEN_DIM)

            # Initialize parameter gradients
            dE = np.zeros_like(E)
            dW_z = np.zeros_like(W_z)
            dW_r = np.zeros_like(W_r)
            dW_h = np.zeros_like(W_h)
            db_z = np.zeros_like(b_z)
            db_r = np.zeros_like(b_r)
            db_h = np.zeros_like(b_h)

            dh = dh_next
            for step in reversed(range(seq_len)):
                h_prev = h_seq[:, step-1] if step > 0 else np.zeros((B, HIDDEN_DIM), np.float32)
                z = z_seq[:, step]
                r = r_seq[:, step]
                h_tilde = h_tilde_seq[:, step]
                concat = concat_seq[:, step]
                concat_r = concat_r_seq[:, step]
                x_emb = x_emb_seq[:, step]

                # dh = dh_next + ... from next step? Actually dh is already the total gradient wrt h at this step.
                # We have h = (1-z)*h_prev + z*h_tilde
                dz = dh * (h_tilde - h_prev)
                dh_tilde = dh * z
                dh_prev = dh * (1 - z)

                # dz = z*(1-z) * dconcat_z
                dz_pre = dz * z * (1 - z)
                # dr = r*(1-r) * dconcat_r
                # dh_tilde = (1 - h_tilde^2) * dconcat_h
                dh_tilde_pre = dh_tilde * (1 - h_tilde * h_tilde)

                # Gradients for W_z, b_z
                dW_z += concat.T @ dz_pre
                db_z += dz_pre.sum(axis=0)

                # Gradients for W_r, b_r
                # Need dconcat_r from dr and dh_tilde_pre
                dr = np.zeros((B, HIDDEN_DIM), np.float32)
                dr += dh_tilde_pre @ W_h[:HIDDEN_DIM].T * h_prev  # derivative of r*h_prev wrt r
                dr_pre = dr * r * (1 - r)
                dW_r += concat.T @ dr_pre
                db_r += dr_pre.sum(axis=0)

                # Gradients for W_h, b_h
                # dconcat_r from dr and dh_tilde_pre
                dconcat_r = np.zeros((B, EMBED_DIM + HIDDEN_DIM), np.float32)
                dconcat_r[:, :HIDDEN_DIM] += dr_pre @ W_r[:HIDDEN_DIM].T
                dconcat_r[:, :HIDDEN_DIM] += dh_tilde_pre @ W_h[:HIDDEN_DIM].T * r
                dconcat_r[:, HIDDEN_DIM:] += dr_pre @ W_r[HIDDEN_DIM:].T
                dconcat_r[:, HIDDEN_DIM:] += dh_tilde_pre @ W_h[HIDDEN_DIM:].T

                dW_h += concat_r.T @ dh_tilde_pre
                db_h += dh_tilde_pre.sum(axis=0)

                # Gradients for concat (from dz_pre)
                dconcat = dz_pre @ W_z.T

                # Add dconcat_r to dconcat
                dconcat += dconcat_r

                # Split dconcat into dh_prev_part and dx_emb
                dh_prev += dconcat[:, :HIDDEN_DIM]
                dx_emb = dconcat[:, HIDDEN_DIM:]

                # Accumulate embedding gradients
                np.add.at(dE, x_batch[:, step], dx_emb)

                dh = dh_prev  # for next iteration

            # Add L2 regularization gradients
            for p, dp in zip(params, [dE, dW_z, dW_r, dW_h, db_z, db_r, db_h, dW_out, db_out]):
                if p is not E:  # typically no L2 on embeddings? but we'll add for all
                    dp += L2 * p

            # Adam update
            t += 1
            grads = [dE, dW_z, dW_r, dW_h, db_z, db_r, db_h, dW_out, db_out]
            for i, (p, g) in enumerate(zip(params, grads)):
                # Clip gradient
                g_norm = np.sqrt(np.sum(g * g))
                if g_norm > CLIP:
                    g *= CLIP / g_norm
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights
    magic = 0x47525531  # 'GRU1'
    header = struct.pack("<5i", magic, EMBED_DIM, HIDDEN_DIM, vocab_size, seq_len)
    out = header
    out += E.astype("<f4").tobytes()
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
    if (hd[0] != 0x47525531) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int embed_dim = hd[1], hidden_dim = hd[2], vocab_size = hd[3], seq_len = hd[4];
    if (embed_dim <= 0 || hidden_dim <= 0 || vocab_size <= 0 || vocab_size > 256 || seq_len != 16) {
        fprintf(stderr, "bad weights dims\n"); return 3;
    }

    size_t expected = 20;
    expected += (size_t)vocab_size * embed_dim * 4;
    expected += 3 * (size_t)(embed_dim + hidden_dim) * hidden_dim * 4;
    expected += 3 * (size_t)hidden_dim * 4;
    expected += (size_t)hidden_dim * vocab_size * 4;
    expected += (size_t)vocab_size * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *E = p; p += vocab_size * embed_dim;
    const float *W_z = p; p += (embed_dim + hidden_dim) * hidden_dim;
    const float *W_r = p; p += (embed_dim + hidden_dim) * hidden_dim;
    const float *W_h = p; p += (embed_dim + hidden_dim) * hidden_dim;
    const float *b_z = p; p += hidden_dim;
    const float *b_r = p; p += hidden_dim;
    const float *b_h = p; p += hidden_dim;
    const float *W_out = p; p += hidden_dim * vocab_size;
    const float *b_out = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(hidden_dim, sizeof(float));
    float *concat = malloc((embed_dim + hidden_dim) * sizeof(float));
    float *concat_r = malloc((embed_dim + hidden_dim) * sizeof(float));
    float *logits = malloc(vocab_size * sizeof(float));
    float *z = malloc(hidden_dim * sizeof(float));
    float *r = malloc(hidden_dim * sizeof(float));
    float *h_tilde = malloc(hidden_dim * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != seq_len) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, seq_len); return 3; }

        memset(h, 0, hidden_dim * sizeof(float));
        for (int step = 0; step < seq_len; step++) {
            unsigned char ch = xi[step];
            const float *emb = E + (size_t)ch * embed_dim;

            // concat = [h, emb]
            memcpy(concat, h, hidden_dim * sizeof(float));
            memcpy(concat + hidden_dim, emb, embed_dim * sizeof(float));

            // z = sigmoid(concat @ W_z + b_z)
            for (int j = 0; j < hidden_dim; j++) {
                float sum = b_z[j];
                for (int k = 0; k < embed_dim + hidden_dim; k++) sum += concat[k] * W_z[(size_t)k * hidden_dim + j];
                z[j] = sigmoidf(sum);
            }

            // r = sigmoid(concat @ W_r + b_r)
            for (int j = 0; j < hidden_dim; j++) {
                float sum = b_r[j];
                for (int k = 0; k < embed_dim + hidden_dim; k++) sum += concat[k] * W_r[(size_t)k * hidden_dim + j];
                r[j] = sigmoidf(sum);
            }

            // concat_r = [r * h, emb]
            for (int j = 0; j < hidden_dim; j++) concat_r[j] = r[j] * h[j];
            memcpy(concat_r + hidden_dim, emb, embed_dim * sizeof(float));

            // h_tilde = tanh(concat_r @ W_h + b_h)
            for (int j = 0; j < hidden_dim; j++) {
                float sum = b_h[j];
                for (int k = 0; k < embed_dim + hidden_dim; k++) sum += concat_r[k] * W_h[(size_t)k * hidden_dim + j];
                h_tilde[j] = tanhf(sum);
            }

            // h = (1 - z) * h + z * h_tilde
            for (int j = 0; j < hidden_dim; j++) {
                h[j] = (1.0f - z[j]) * h[j] + z[j] * h_tilde[j];
            }
        }

        // logits = h @ W_out + b_out
        for (int c = 0; c < vocab_size; c++) {
            float sum = b_out[c];
            for (int j = 0; j < hidden_dim; j++) sum += h[j] * W_out[(size_t)j * vocab_size + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < vocab_size; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(h); free(concat); free(concat_r); free(logits); free(z); free(r); free(h_tilde);
    if (x) free(x);
    free(wb);
    return 0;
}
```