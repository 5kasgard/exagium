```hypothesis
Family: label-gru (one-layer GRU with embeddings). Character-level language modeling benefits from sequential modeling; a small GRU can capture dependencies across the 16-byte context better than n-grams or fixed-window MLPs. With 24k training examples, a hidden size of 128 should fit without severe overfitting. If dev accuracy does not exceed 0.52 (label-kn's 0.5157) or inference cost exceeds ~50k instructions/item, the approach fails.
```

```python
"""label-gru: one-layer GRU with embeddings for next-byte prediction.
train.py: deterministic (seed 1), single thread, numpy only.
Weights format: magic 0x47525531, d=16, H, C=65; then float32 arrays in order:
emb[256,H], Wz_in[H,H], Wz_hid[H,H], bz[H], Wr_in[H,H], Wr_hid[H,H], br[H],
Wh_in[H,H], Wh_hid[H,H], bh[H], Wout[H,C], bout[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
H = 128
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 30
VALID_FRAC = 0.2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def gru_forward(x_seq, h0, params):
    """x_seq: (T, B, H) embeddings, h0: (B, H). Returns h_seq (T, B, H), cache for backward."""
    Wz_in, Wz_hid, bz, Wr_in, Wr_hid, br, Wh_in, Wh_hid, bh = params
    T, B, H = x_seq.shape
    h = h0.copy()
    h_seq = np.zeros((T, B, H), dtype=np.float32)
    # cache: store pre-activations and gates
    z_seq = np.zeros((T, B, H), dtype=np.float32)
    r_seq = np.zeros((T, B, H), dtype=np.float32)
    h_tilde_seq = np.zeros((T, B, H), dtype=np.float32)
    for t in range(T):
        x = x_seq[t]
        z = sigmoid(x @ Wz_in + h @ Wz_hid + bz)
        r = sigmoid(x @ Wr_in + h @ Wr_hid + br)
        h_tilde = np.tanh(x @ Wh_in + (r * h) @ Wh_hid + bh)
        h = (1 - z) * h + z * h_tilde
        h_seq[t] = h
        z_seq[t] = z
        r_seq[t] = r
        h_tilde_seq[t] = h_tilde
    cache = (x_seq, h_seq, z_seq, r_seq, h_tilde_seq, h0)
    return h_seq, cache

def gru_backward(dh_next, cache, params):
    """dh_next: (T, B, H) gradient wrt h_seq. Returns gradients for params and dx_seq."""
    Wz_in, Wz_hid, bz, Wr_in, Wr_hid, br, Wh_in, Wh_hid, bh = params
    x_seq, h_seq, z_seq, r_seq, h_tilde_seq, h0 = cache
    T, B, H = x_seq.shape
    # Gradients for params
    dWz_in = np.zeros_like(Wz_in)
    dWz_hid = np.zeros_like(Wz_hid)
    dbz = np.zeros_like(bz)
    dWr_in = np.zeros_like(Wr_in)
    dWr_hid = np.zeros_like(Wr_hid)
    dbr = np.zeros_like(br)
    dWh_in = np.zeros_like(Wh_in)
    dWh_hid = np.zeros_like(Wh_hid)
    dbh = np.zeros_like(bh)
    dx_seq = np.zeros_like(x_seq)
    dh = dh_next.copy()
    for t in reversed(range(T)):
        x = x_seq[t]
        h_prev = h_seq[t-1] if t > 0 else h0
        z = z_seq[t]
        r = r_seq[t]
        h_tilde = h_tilde_seq[t]
        h = h_seq[t]
        # dh = (1 - z) * dh_next + z * dh_tilde? Actually h = (1-z)*h_prev + z*h_tilde
        # We have dh (gradient from above) already includes contributions from later steps and output.
        # Compute gradients for this step:
        # h = h_prev + z * (h_tilde - h_prev)
        dh_tilde = dh * z
        dz = dh * (h_tilde - h_prev)
        dh_prev = dh * (1 - z)
        # Backprop through h_tilde = tanh(Wh_in x + Wh_hid (r * h_prev) + bh)
        dtanh = dh_tilde * (1 - h_tilde**2)
        dWh_in += x.T @ dtanh
        dWh_hid += (r * h_prev).T @ dtanh
        dbh += dtanh.sum(axis=0)
        dx = dtanh @ Wh_in.T
        d_rh = dtanh @ Wh_hid.T  # gradient wrt (r * h_prev)
        # Backprop through r = sigmoid(Wr_in x + Wr_hid h_prev + br)
        dr = d_rh * h_prev
        dsig_r = dr * r * (1 - r)
        dWr_in += x.T @ dsig_r
        dWr_hid += h_prev.T @ dsig_r
        dbr += dsig_r.sum(axis=0)
        dx += dsig_r @ Wr_in.T
        dh_prev += dsig_r @ Wr_hid.T
        # Backprop through z = sigmoid(Wz_in x + Wz_hid h_prev + bz)
        dsig_z = dz * z * (1 - z)
        dWz_in += x.T @ dsig_z
        dWz_hid += h_prev.T @ dsig_z
        dbz += dsig_z.sum(axis=0)
        dx += dsig_z @ Wz_in.T
        dh_prev += dsig_z @ Wz_hid.T
        dx_seq[t] = dx
        dh = dh_prev  # propagate to previous step
    return (dWz_in, dWz_hid, dbz, dWr_in, dWr_hid, dbr, dWh_in, dWh_hid, dbh), dx_seq

def main():
    card = json.load(open(sys.argv[1]))
    X_recs = records(sys.argv[2])
    y_recs = records(sys.argv[3])
    X = np.frombuffer(b"".join(X_recs), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in y_recs], dtype=np.int64)
    n, d = X.shape
    C = card["classes"]
    assert d == 16 and C == 65

    # Split train/valid (last 20% for tuning)
    split = int(n * (1 - VALID_FRAC))
    idx = np.arange(n)
    rng = np.random.default_rng(SEED)
    rng.shuffle(idx)
    train_idx, valid_idx = idx[:split], idx[split:]
    X_train, y_train = X[train_idx], y[train_idx]
    X_valid, y_valid = X[valid_idx], y[valid_idx]

    # Initialize parameters
    emb = (rng.normal(0, 1/math.sqrt(H), (256, H))).astype(np.float32)
    def xavier(shape):
        return (rng.uniform(-1, 1, shape) * math.sqrt(6.0 / sum(shape))).astype(np.float32)
    Wz_in = xavier((H, H)); Wz_hid = xavier((H, H)); bz = np.zeros(H, np.float32)
    Wr_in = xavier((H, H)); Wr_hid = xavier((H, H)); br = np.zeros(H, np.float32)
    Wh_in = xavier((H, H)); Wh_hid = xavier((H, H)); bh = np.zeros(H, np.float32)
    Wout = xavier((H, C)); bout = np.zeros(C, np.float32)
    params = [Wz_in, Wz_hid, bz, Wr_in, Wr_hid, br, Wh_in, Wh_hid, bh]
    out_params = [Wout, bout]
    all_params = params + out_params

    # Adam state
    m = [np.zeros_like(p) for p in all_params]
    v = [np.zeros_like(p) for p in all_params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    best_valid_acc = -1.0
    best_params = None

    for epoch in range(EPOCHS):
        order = rng.permutation(len(X_train))
        for s in range(0, len(X_train), BATCH):
            batch_idx = order[s:s+BATCH]
            xb = X_train[batch_idx]  # (B, 16)
            yb = y_train[batch_idx]
            B = len(xb)
            # Embedding lookup: (16, B, H)
            x_emb = emb[xb.T]  # (16, B, H)
            h0 = np.zeros((B, H), dtype=np.float32)
            # Forward
            h_seq, cache = gru_forward(x_emb, h0, params)
            h_last = h_seq[-1]  # (B, H)
            logits = h_last @ Wout + bout  # (B, C)
            # Softmax + cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            loss = -np.log(probs[np.arange(B), yb] + 1e-12).mean()
            # Gradient on logits
            dlogits = probs.copy()
            dlogits[np.arange(B), yb] -= 1.0
            dlogits /= B
            # Backprop output layer
            dWout = h_last.T @ dlogits
            dbout = dlogits.sum(axis=0)
            dh_last = dlogits @ Wout.T
            # Backprop through time
            dh_seq = np.zeros_like(h_seq)
            dh_seq[-1] = dh_last
            dparams_gru, dx_emb = gru_backward(dh_seq, cache, params)
            # Embedding gradients
            demb = np.zeros_like(emb)
            # dx_emb is (16, B, H), xb is (B, 16)
            for t_step in range(16):
                np.add.at(demb, xb[:, t_step], dx_emb[t_step])
            # L2 regularization
            for p, dp in zip(all_params, dparams_gru + [dWout, dbout]):
                dp += L2 * p
            # Adam update
            t += 1
            grads = dparams_gru + [dWout, dbout]
            for i, (p, g) in enumerate(zip(all_params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

        # Validation
        if len(X_valid) > 0:
            xv_emb = emb[X_valid.T]
            hv_seq, _ = gru_forward(xv_emb, np.zeros((len(X_valid), H), np.float32), params)
            logits_v = hv_seq[-1] @ Wout + bout
            preds = logits_v.argmax(axis=1)
            acc = (preds == y_valid).mean()
            if acc > best_valid_acc:
                best_valid_acc = acc
                best_params = [p.copy() for p in all_params]

    # Retrain on all data with best hyperparameters? We'll just use the best params from validation.
    # If we want to retrain on all data, we could, but time is limited. We'll use the best_params.
    if best_params is not None:
        all_params = best_params

    # Pack weights
    emb, Wz_in, Wz_hid, bz, Wr_in, Wr_hid, br, Wh_in, Wh_hid, bh, Wout, bout = all_params
    magic = 0x47525531  # "GRU1"
    header = struct.pack("<4i", magic, d, H, C)
    # Order as per spec
    arrays = [emb, Wz_in, Wz_hid, bz, Wr_in, Wr_hid, br, Wh_in, Wh_hid, bh, Wout, bout]
    body = b"".join(arr.astype("<f4").tobytes() for arr in arrays)
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-gru inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output: 1 byte class index.
 * Weights format: magic 0x47525531, d=16, H, C=65; then float32 arrays:
 * emb[256*H], Wz_in[H*H], Wz_hid[H*H], bz[H], Wr_in[H*H], Wr_hid[H*H], br[H],
 * Wh_in[H*H], Wh_hid[H*H], bh[H], Wout[H*C], bout[C]. */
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
    if (nw < 16 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 16 || C != 65 || H <= 0) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected = 16
        + 4L * (256L * H
                + 6L * H * H   // Wz_in, Wz_hid, Wr_in, Wr_hid, Wh_in, Wh_hid
                + 3L * H       // bz, br, bh
                + H * C        // Wout
                + C);          // bout
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *emb = p; p += 256 * H;
    const float *Wz_in = p; p += H * H;
    const float *Wz_hid = p; p += H * H;
    const float *bz = p; p += H;
    const float *Wr_in = p; p += H * H;
    const float *Wr_hid = p; p += H * H;
    const float *br = p; p += H;
    const float *Wh_in = p; p += H * H;
    const float *Wh_hid = p; p += H * H;
    const float *bh = p; p += H;
    const float *Wout = p; p += H * C;
    const float *bout = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *h_new = malloc(H * sizeof(float));
    float *z = malloc(H * sizeof(float));
    float *r = malloc(H * sizeof(float));
    float *h_tilde = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int t = 0; t < d; t++) {
            const float *e = emb + xi[t] * H;
            // z = sigmoid(e @ Wz_in + h @ Wz_hid + bz)
            for (int j = 0; j < H; j++) {
                float sum = bz[j];
                for (int k = 0; k < H; k++) sum += e[k] * Wz_in[k * H + j];
                for (int k = 0; k < H; k++) sum += h[k] * Wz_hid[k * H + j];
                z[j] = sigmoidf(sum);
            }
            // r = sigmoid(e @ Wr_in + h @ Wr_hid + br)
            for (int j = 0; j < H; j++) {
                float sum = br[j];
                for (int k = 0; k < H; k++) sum += e[k] * Wr_in[k * H + j];
                for (int k = 0; k < H; k++) sum += h[k] * Wr_hid[k * H + j];
                r[j] = sigmoidf(sum);
            }
            // h_tilde = tanh(e @ Wh_in + (r * h) @ Wh_hid + bh)
            for (int j = 0; j < H; j++) {
                float sum = bh[j];
                for (int k = 0; k < H; k++) sum += e[k] * Wh_in[k * H + j];
                for (int k = 0; k < H; k++) sum += r[k] * h[k] * Wh_hid[k * H + j];
                h_tilde[j] = tanhf(sum);
            }
            // h = (1 - z) * h + z * h_tilde
            for (int j = 0; j < H; j++) {
                h[j] = (1.0f - z[j]) * h[j] + z[j] * h_tilde[j];
            }
        }
        // Output layer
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
    return 0;
}
```