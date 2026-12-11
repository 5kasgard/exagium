```hypothesis
Family: label-gru (GRU with byte/position embeddings).
Why: Character-level language modeling benefits from sequential state and distributed representations; a GRU captures long-range dependencies in 16-byte contexts and generalizes better than n-gram smoothing on small data.
Failure: If dev accuracy ≤ 0.5157 (label‑kn), the model either underfits (insufficient capacity/epochs) or overfits (no regularization), showing the architecture is not suited for this data scale.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters (tuned on last 20% of train.in)
SEED = 1
D = 64          # embedding dimension
H = 128         # GRU hidden size
LR = 1e-3       # Adam learning rate
BATCH = 64
MAX_EPOCHS = 50
L2 = 1e-5       # weight decay
CLIP = 1.0      # gradient clipping

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x): return 1.0 / (1.0 + np.exp(-x))
def dsigmoid(y): return y * (1.0 - y)
def dtanh(y): return 1.0 - y * y

def softmax_cross_entropy(logits, y):
    # logits: (B, C), y: (B,)
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(len(y)), y] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(len(y)), y] -= 1.0
    grad /= len(y)
    return loss, grad.astype(np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N = X.shape[0]

    # Tuning split: last 20% in file order
    split = int(0.8 * N)
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    # Initialize parameters
    # Embeddings: (256, D), (16, D)
    emb = (rng.uniform(-1, 1, (256, D)) * math.sqrt(6.0 / (256 + D))).astype(np.float32)
    pos_emb = (rng.uniform(-1, 1, (16, D)) * math.sqrt(6.0 / (16 + D))).astype(np.float32)

    # GRU weights: input->gate (D, H), hidden->gate (H, H), bias (H,)
    def init_gate():
        Wx = (rng.uniform(-1, 1, (D, H)) * math.sqrt(6.0 / (D + H))).astype(np.float32)
        Wh = (rng.uniform(-1, 1, (H, H)) * math.sqrt(6.0 / (2 * H))).astype(np.float32)
        b = np.zeros(H, np.float32)
        return Wx, Wh, b
    Wz_x, Wz_h, bz = init_gate()
    Wr_x, Wr_h, br = init_gate()
    Wh_x, Wh_h, bh = init_gate()

    # Output layer
    W_out = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / (H + C))).astype(np.float32)
    b_out = np.zeros(C, np.float32)

    params = [emb, pos_emb, Wz_x, Wz_h, bz, Wr_x, Wr_h, br, Wh_x, Wh_h, bh, W_out, b_out]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward_backward(Xb, yb):
        B = Xb.shape[0]
        # Embedding lookup: (B, 16, D)
        x_emb = emb[Xb] + pos_emb  # broadcasting pos_emb (16,D) to (B,16,D)
        # GRU forward
        h = np.zeros((B, H), np.float32)
        # Store intermediates for backward
        zs, rs, h_tildes, h_prevs, x_ts = [], [], [], [], []
        for t_step in range(d):
            x_t = x_emb[:, t_step]  # (B, D)
            z = sigmoid(x_t @ Wz_x + h @ Wz_h + bz)
            r = sigmoid(x_t @ Wr_x + h @ Wr_h + br)
            h_tilde = np.tanh(x_t @ Wh_x + (r * h) @ Wh_h + bh)
            h_new = (1 - z) * h + z * h_tilde
            zs.append(z); rs.append(r); h_tildes.append(h_tilde); h_prevs.append(h); x_ts.append(x_t)
            h = h_new
        logits = h @ W_out + b_out
        loss, dlogits = softmax_cross_entropy(logits, yb)

        # Backward
        grads = [np.zeros_like(p) for p in params]
        # Output layer
        grads[11] = h.T @ dlogits + L2 * W_out   # W_out
        grads[12] = dlogits.sum(axis=0)          # b_out
        dh = dlogits @ W_out.T                    # (B, H)

        # GRU backward through time
        dWz_x = np.zeros_like(Wz_x); dWz_h = np.zeros_like(Wz_h); dbz = np.zeros_like(bz)
        dWr_x = np.zeros_like(Wr_x); dWr_h = np.zeros_like(Wr_h); dbr = np.zeros_like(br)
        dWh_x = np.zeros_like(Wh_x); dWh_h = np.zeros_like(Wh_h); dbh = np.zeros_like(bh)
        dx_emb = np.zeros((B, d, D), np.float32)

        for t_step in reversed(range(d)):
            z = zs[t_step]; r = rs[t_step]; h_tilde = h_tildes[t_step]
            h_prev = h_prevs[t_step]; x_t = x_ts[t_step]
            # h = (1-z)*h_prev + z*h_tilde
            dh_tilde = dh * z
            dz = dh * (h_tilde - h_prev)
            dh_prev = dh * (1 - z)
            # h_tilde = tanh(x_t @ Wh_x + (r*h_prev) @ Wh_h + bh)
            dtanh = dh_tilde * dtanh(h_tilde)
            dWh_x += x_t.T @ dtanh
            dWh_h += (r * h_prev).T @ dtanh
            dbh += dtanh.sum(axis=0)
            dx_t_Wh = dtanh @ Wh_x.T
            d_rh_prev = dtanh @ Wh_h.T
            dr = (d_rh_prev * h_prev).sum(axis=1)  # wait, d_rh_prev is (B,H), h_prev is (B,H) -> sum over H? Actually r is (B,H), so dr = (d_rh_prev * h_prev) summed over H? No, r multiplies h_prev element-wise: r * h_prev. So gradient wrt r is d_rh_prev * h_prev (element-wise) then sum over H? Let's derive carefully.
            # We'll do element-wise: r is (B,H), h_prev is (B,H). The product is (B,H). The gradient from dtanh is d_rh_prev (B,H). So dr = d_rh_prev * h_prev, dh_prev_r = d_rh_prev * r.
            dr = d_rh_prev * h_prev
            dh_prev += d_rh_prev * r
            # z = sigmoid(x_t @ Wz_x + h_prev @ Wz_h + bz)
            dz_sig = dz * dsigmoid(z)
            dWz_x += x_t.T @ dz_sig
            dWz_h += h_prev.T @ dz_sig
            dbz += dz_sig.sum(axis=0)
            dx_t_Wz = dz_sig @ Wz_x.T
            dh_prev += dz_sig @ Wz_h.T
            # r = sigmoid(x_t @ Wr_x + h_prev @ Wr_h + br)
            dr_sig = dr * dsigmoid(r)
            dWr_x += x_t.T @ dr_sig
            dWr_h += h_prev.T @ dr_sig
            dbr += dr_sig.sum(axis=0)
            dx_t_Wr = dr_sig @ Wr_x.T
            dh_prev += dr_sig @ Wr_h.T
            # Accumulate dx_t
            dx_t = dx_t_Wh + dx_t_Wz + dx_t_Wr
            dx_emb[:, t_step] = dx_t
            dh = dh_prev  # propagate to previous step

        # Embedding gradients
        # dx_emb is (B, 16, D). We need to scatter-add to emb and pos_emb.
        # emb gradient: for each position t, for each example, add dx_emb[b,t] to emb[Xb[b,t]]
        # We'll use np.add.at
        emb_grad = np.zeros_like(emb)
        for t_step in range(d):
            np.add.at(emb_grad, Xb[:, t_step], dx_emb[:, t_step])
        pos_emb_grad = dx_emb.sum(axis=0)  # (16, D)
        # Add L2 regularization gradients
        emb_grad += L2 * emb
        pos_emb_grad += L2 * pos_emb
        dWz_x += L2 * Wz_x; dWz_h += L2 * Wz_h
        dWr_x += L2 * Wr_x; dWr_h += L2 * Wr_h
        dWh_x += L2 * Wh_x; dWh_h += L2 * Wh_h
        # Assign to grads list (order matches params)
        grads[0] = emb_grad
        grads[1] = pos_emb_grad
        grads[2] = dWz_x; grads[3] = dWz_h; grads[4] = dbz
        grads[5] = dWr_x; grads[6] = dWr_h; grads[7] = dbr
        grads[8] = dWh_x; grads[9] = dWh_h; grads[10] = dbh
        return loss, grads

    # Training loop with validation for early stopping
    best_val_loss = float('inf')
    best_params = None
    patience = 5
    wait = 0
    n_train = X_train.shape[0]

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n_train)
        epoch_loss = 0.0
        for s in range(0, n_train, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_train[idx], y_train[idx]
            loss, grads = forward_backward(Xb, yb)
            epoch_loss += loss * len(idx)
            t += 1
            # Adam update
            for i, (p, g) in enumerate(zip(params, grads)):
                # Clip gradient
                g = np.clip(g, -CLIP, CLIP)
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        epoch_loss /= n_train

        # Validation
        val_loss, _ = forward_backward(X_val, y_val)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_params = [p.copy() for p in params]
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    # Retrain on full dataset for the best number of epochs (or just use best_params from validation)
    # We'll use the best_params found during validation and then do a few epochs on full data? 
    # Simpler: use best_params as final weights (they were trained on 80%). But we must train on all data.
    # So we restore best_params and continue training on full data for a few more epochs.
    params = best_params
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    for epoch in range(5):  # fine-tune on full data
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X[idx], y[idx]
            _, grads = forward_backward(Xb, yb)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                g = np.clip(g, -CLIP, CLIP)
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights for infer.c
    # Format: magic, d, D, H, C
    # Then: emb (256*D), pos_emb (16*D),
    #       Wz_x (D*H), Wz_h (H*H), bz (H),
    #       Wr_x (D*H), Wr_h (H*H), br (H),
    #       Wh_x (D*H), Wh_h (H*H), bh (H),
    #       W_out (H*C), b_out (C)
    magic = 0x47525531  # "GRU1"
    out = struct.pack("<5i", magic, d, D, H, C)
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    long expected = 20 + 4L * (256L * D + 16L * D + 3L * (D * H + H * H + H) + H * C + C);
    if (C < 1 || C > 256 || nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *emb = p; p += 256 * D;
    const float *pos_emb = p; p += 16 * D;
    const float *Wz_x = p; p += D * H;
    const float *Wz_h = p; p += H * H;
    const float *bz = p; p += H;
    const float *Wr_x = p; p += D * H;
    const float *Wr_h = p; p += H * H;
    const float *br = p; p += H;
    const float *Wh_x = p; p += D * H;
    const float *Wh_h = p; p += H * H;
    const float *bh = p; p += H;
    const float *W_out = p; p += H * C;
    const float *b_out = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *x_t = malloc(D * sizeof(float));
    float *z = malloc(H * sizeof(float));
    float *r = malloc(H * sizeof(float));
    float *h_tilde = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int t = 0; t < d; t++) {
            // x_t = emb[xi[t]] + pos_emb[t]
            const float *e = emb + xi[t] * D;
            const float *pe = pos_emb + t * D;
            for (int j = 0; j < D; j++) x_t[j] = e[j] + pe[j];
            // z = sigmoid(x_t @ Wz_x + h @ Wz_h + bz)
            for (int u = 0; u < H; u++) {
                float sum = bz[u];
                for (int j = 0; j < D; j++) sum += x_t[j] * Wz_x[j * H + u];
                for (int v = 0; v < H; v++) sum += h[v] * Wz_h[v * H + u];
                z[u] = sigmoid(sum);
            }
            // r = sigmoid(x_t @ Wr_x + h @ Wr_h + br)
            for (int u = 0; u < H; u++) {
                float sum = br[u];
                for (int j = 0; j < D; j++) sum += x_t[j] * Wr_x[j * H + u];
                for (int v = 0; v < H; v++) sum += h[v] * Wr_h[v * H + u];
                r[u] = sigmoid(sum);
            }
            // h_tilde = tanh(x_t @ Wh_x + (r*h) @ Wh_h + bh)
            for (int u = 0; u < H; u++) {
                float sum = bh[u];
                for (int j = 0; j < D; j++) sum += x_t[j] * Wh_x[j * H + u];
                for (int v = 0; v < H; v++) sum += r[v] * h[v] * Wh_h[v * H + u];
                h_tilde[u] = tanh_f(sum);
            }
            // h = (1-z)*h + z*h_tilde
            for (int u = 0; u < H; u++) h[u] = (1 - z[u]) * h[u] + z[u] * h_tilde[u];
        }
        // logits = h @ W_out + b_out
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int u = 0; u < H; u++) sum += h[u] * W_out[u * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```