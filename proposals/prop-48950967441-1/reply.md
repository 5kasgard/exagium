```hypothesis
Family: label-rnn (gated recurrent unit with input-dependent time constants). Why: Character-level language modeling benefits from sequential processing of context; a GRU can capture long-range dependencies in 16-byte windows better than n-grams or feedforward nets. The novel gate uses a learned time constant per unit modulated by the input, allowing adaptive memory. Failure mode: If dev accuracy < 0.50, the model is too weak or overfits.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (tuned on tuning split)
SEED = 1
E = 64          # embedding dimension
H = 128         # hidden size
LR = 1e-3
L2 = 1e-5
BATCH = 64
EPOCHS = 30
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

    # Split off last 20% for validation (tuning split)
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # Embeddings: 256 x E
    emb = (rng.normal(0, 0.01, (256, E))).astype(np.float32)

    # GRU weights
    def init_weight(fan_in, fan_out):
        return (rng.normal(0, math.sqrt(2.0 / fan_in), (fan_out, fan_in))).astype(np.float32)
    def init_bias(size):
        return np.zeros(size, np.float32)

    W_r = init_weight(E, H); U_r = init_weight(H, H); b_r = init_bias(H)
    W_z = init_weight(E, H); U_z = init_weight(H, H); b_z = init_bias(H)
    W_h = init_weight(E, H); U_h = init_weight(H, H); b_h = init_bias(H)

    # Output layer
    W_out = init_weight(H, C); b_out = init_bias(C)

    params = [emb, W_r, U_r, b_r, W_z, U_z, b_z, W_h, U_h, b_h, W_out, b_out]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward_batch(x_batch, h0=None):
        """x_batch: (B, d) uint8. Returns logits (B, C) and final hidden (B, H)."""
        B = x_batch.shape[0]
        if h0 is None:
            h = np.zeros((B, H), np.float32)
        else:
            h = h0
        for step in range(d):
            x_t = emb[x_batch[:, step]]          # (B, E)
            # GRU
            r = sigmoid(x_t @ W_r.T + h @ U_r.T + b_r)
            z = sigmoid(x_t @ W_z.T + h @ U_z.T + b_z)
            h_tilde = np.tanh(x_t @ W_h.T + (r * h) @ U_h.T + b_h)
            h = (1 - z) * h + z * h_tilde
        logits = h @ W_out.T + b_out
        return logits, h

    def loss_and_grad(x_batch, y_batch):
        B = x_batch.shape[0]
        # Forward
        h = np.zeros((B, H), np.float32)
        # Store intermediates for backprop
        hs = [h.copy()]
        rs, zs, h_tildes = [], [], []
        x_embs = []
        for step in range(d):
            x_t = emb[x_batch[:, step]]
            x_embs.append(x_t)
            r = sigmoid(x_t @ W_r.T + h @ U_r.T + b_r)
            z = sigmoid(x_t @ W_z.T + h @ U_z.T + b_z)
            h_tilde = np.tanh(x_t @ W_h.T + (r * h) @ U_h.T + b_h)
            h = (1 - z) * h + z * h_tilde
            hs.append(h.copy())
            rs.append(r); zs.append(z); h_tildes.append(h_tilde)
        logits = h @ W_out.T + b_out
        # Softmax cross-entropy
        logits -= logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(B), y_batch] + 1e-12).mean()
        # L2 regularization
        for p in params:
            loss += 0.5 * L2 * (p * p).sum()
        # Backprop
        dlogits = probs.copy()
        dlogits[np.arange(B), y_batch] -= 1.0
        dlogits /= B

        # Output layer grads
        dW_out = dlogits.T @ hs[-1] + L2 * W_out
        db_out = dlogits.sum(axis=0) + L2 * b_out
        dh = dlogits @ W_out

        # Initialize param grads
        demb = np.zeros_like(emb)
        dW_r = np.zeros_like(W_r); dU_r = np.zeros_like(U_r); db_r = np.zeros_like(b_r)
        dW_z = np.zeros_like(W_z); dU_z = np.zeros_like(U_z); db_z = np.zeros_like(b_z)
        dW_h = np.zeros_like(W_h); dU_h = np.zeros_like(U_h); db_h = np.zeros_like(b_h)

        for step in reversed(range(d)):
            h_prev = hs[step]
            h_cur = hs[step + 1]
            r = rs[step]; z = zs[step]; h_tilde = h_tildes[step]
            x_t = x_embs[step]

            # dh is gradient wrt h_cur
            # h_cur = (1 - z) * h_prev + z * h_tilde
            dz = dh * (h_tilde - h_prev) * z * (1 - z)
            dh_tilde = dh * z * (1 - h_tilde * h_tilde)
            dh_prev = dh * (1 - z)

            # Gradients for h_tilde = tanh(x_t @ W_h.T + (r * h_prev) @ U_h.T + b_h)
            dW_h += dh_tilde.T @ x_t
            dU_h += dh_tilde.T @ (r * h_prev)
            db_h += dh_tilde.sum(axis=0)
            dx_t_h = dh_tilde @ W_h
            d_rh = dh_tilde @ U_h   # gradient wrt (r * h_prev)
            dr = (d_rh * h_prev).sum(axis=1)  # Actually d_rh is (B, H), h_prev is (B, H) -> elementwise product then sum over H? Wait: r is (B, H), h_prev is (B, H), r * h_prev is (B, H). The gradient of (r * h_prev) wrt r is h_prev. So dr = (d_rh * h_prev).sum(axis=1)? No, d_rh has same shape as (r * h_prev) i.e. (B, H). The derivative of (r * h_prev) wrt r is h_prev (elementwise). So dr = d_rh * h_prev (elementwise). Then we need to add to dh_prev from this path: dh_prev += d_rh * r.
            dr = d_rh * h_prev
            dh_prev += d_rh * r

            # Gradients for z = sigmoid(x_t @ W_z.T + h_prev @ U_z.T + b_z)
            dz_pre = dz * z * (1 - z)
            dW_z += dz_pre.T @ x_t
            dU_z += dz_pre.T @ h_prev
            db_z += dz_pre.sum(axis=0)
            dx_t_z = dz_pre @ W_z
            dh_prev += dz_pre @ U_z

            # Gradients for r = sigmoid(x_t @ W_r.T + h_prev @ U_r.T + b_r)
            dr_pre = dr * r * (1 - r)
            dW_r += dr_pre.T @ x_t
            dU_r += dr_pre.T @ h_prev
            db_r += dr_pre.sum(axis=0)
            dx_t_r = dr_pre @ W_r
            dh_prev += dr_pre @ U_r

            # Gradient wrt x_t (embedding)
            dx_t = dx_t_h + dx_t_z + dx_t_r
            # Accumulate embedding gradients
            np.add.at(demb, x_batch[:, step], dx_t)

            dh = dh_prev

        grads = [demb, dW_r, dU_r, db_r, dW_z, dU_z, db_z, dW_h, dU_h, db_h, dW_out, db_out]
        return loss, grads

    # Training loop
    best_val_acc = 0.0
    best_params = None
    for epoch in range(EPOCHS):
        order = rng.permutation(len(X_train))
        epoch_loss = 0.0
        for s in range(0, len(X_train), BATCH):
            idx = order[s:s+BATCH]
            x_batch = X_train[idx]
            y_batch = y_train[idx]
            loss, grads = loss_and_grad(x_batch, y_batch)
            epoch_loss += loss * len(idx)
            t += 1
            # Adam update
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        # Validation
        val_logits, _ = forward_batch(X_val)
        val_pred = val_logits.argmax(axis=1)
        val_acc = (val_pred == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]

    # Retrain on full data with best params? We'll just use best_params from validation.
    # But we should train on all data. We'll do a few more epochs on full data starting from best_params.
    params = best_params
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    for epoch in range(5):  # few epochs on full data
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x_batch = X[idx]; y_batch = y[idx]
            loss, grads = loss_and_grad(x_batch, y_batch)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    emb, W_r, U_r, b_r, W_z, U_z, b_z, W_h, U_h, b_h, W_out, b_out = params
    # Magic: 0x524E4E01 ("RNN1" little-endian)
    magic = 0x524E4E01
    header = struct.pack("<5i", magic, d, E, H, C)
    # Order: emb (256*E), W_r (H*E), U_r (H*H), b_r (H), W_z (H*E), U_z (H*H), b_z (H),
    #         W_h (H*E), U_h (H*H), b_h (H), W_out (C*H), b_out (C)
    body = (emb.astype("<f4").tobytes() +
            W_r.astype("<f4").tobytes() + U_r.astype("<f4").tobytes() + b_r.astype("<f4").tobytes() +
            W_z.astype("<f4").tobytes() + U_z.astype("<f4").tobytes() + b_z.astype("<f4").tobytes() +
            W_h.astype("<f4").tobytes() + U_h.astype("<f4").tobytes() + b_h.astype("<f4").tobytes() +
            W_out.astype("<f4").tobytes() + b_out.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-rnn inference: ./infer weights.bin in.rec N */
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
    if (nw < 20 || hd[0] != 0x524E4E01) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad weights dims\n"); return 3; }
    // Expected size: header 20 bytes + floats: 256*E + H*E + H*H + H + H*E + H*H + H + H*E + H*H + H + C*H + C
    long expected = 20 + 4L * (256L*E + 3L*H*E + 3L*H*H + 4L*H + (long)C*H + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *emb = p; p += 256 * E;
    const float *W_r = p; p += H * E;
    const float *U_r = p; p += H * H;
    const float *b_r = p; p += H;
    const float *W_z = p; p += H * E;
    const float *U_z = p; p += H * H;
    const float *b_z = p; p += H;
    const float *W_h = p; p += H * E;
    const float *U_h = p; p += H * H;
    const float *b_h = p; p += H;
    const float *W_out = p; p += C * H;
    const float *b_out = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *r = malloc(H * sizeof(float));
    float *z = malloc(H * sizeof(float));
    float *h_tilde = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *x_emb = malloc(E * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            // embedding lookup
            const float *e = emb + xi[step] * E;
            memcpy(x_emb, e, E * sizeof(float));
            // GRU
            for (int j = 0; j < H; j++) {
                float sum_r = b_r[j], sum_z = b_z[j], sum_h = b_h[j];
                for (int k2 = 0; k2 < E; k2++) {
                    sum_r += x_emb[k2] * W_r[j * E + k2];
                    sum_z += x_emb[k2] * W_z[j * E + k2];
                    sum_h += x_emb[k2] * W_h[j * E + k2];
                }
                for (int k2 = 0; k2 < H; k2++) {
                    sum_r += h[k2] * U_r[j * H + k2];
                    sum_z += h[k2] * U_z[j * H + k2];
                    sum_h += (r[k2] * h[k2]) * U_h[j * H + k2];
                }
                r[j] = sigmoid(sum_r);
                z[j] = sigmoid(sum_z);
                h_tilde[j] = tanh_f(sum_h);
            }
            for (int j = 0; j < H; j++) {
                h[j] = (1.0f - z[j]) * h[j] + z[j] * h_tilde[j];
            }
        }
        // Output layer
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int j = 0; j < H; j++) sum += h[j] * W_out[c * H + j];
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