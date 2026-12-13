```hypothesis
Family: label-gru (character-level GRU with embeddings). A small GRU can model sequential dependencies in the 16-byte context better than fixed-order n-grams. With embedding size 32, hidden size 64, and Adam optimization, it should exceed Kneser-Ney's 0.5157 dev accuracy while keeping inference cost low (a few thousand ops/item). If validation accuracy on the tuning split does not reach 0.51, the model fails to beat the baseline.
```

```python
"""label-gru: GRU language model for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (tuned on the last 20% of train.in)
EMBED_DIM = 32
HIDDEN_DIM = 64
LR = 1e-3
BATCH = 64
MAX_EPOCHS = 50
SEED = 1
VAL_FRACTION = 0.2

MAGIC = 0x47525547  # "GRUG"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def gru_forward(x_emb, h_prev, Wz, Wr, Wh, bz, br, bh):
    """x_emb: (B, E), h_prev: (B, H) -> h_next: (B, H), cache for backward"""
    B, E = x_emb.shape
    H = HIDDEN_DIM
    concat = np.hstack([x_emb, h_prev])  # (B, E+H)
    z = sigmoid(concat @ Wz + bz)
    r = sigmoid(concat @ Wr + br)
    concat_r = np.hstack([x_emb, r * h_prev])
    h_tilde = np.tanh(concat_r @ Wh + bh)
    h_next = (1 - z) * h_prev + z * h_tilde
    cache = (x_emb, h_prev, z, r, h_tilde, concat, concat_r)
    return h_next, cache

def gru_backward(dh_next, cache, Wz, Wr, Wh):
    x_emb, h_prev, z, r, h_tilde, concat, concat_r = cache
    B, E = x_emb.shape
    H = HIDDEN_DIM
    # dh_next: (B, H)
    dz = dh_next * (h_tilde - h_prev) * z * (1 - z)          # (B, H)
    dr = dh_next * z * (1 - h_tilde**2) * h_prev @ Wh[E:, :].T  # (B, H) * (H, H) -> (B, H) but need to multiply by r*(1-r)
    # Actually: d(h_tilde) = dh_next * z * (1 - h_tilde^2)
    dh_tilde = dh_next * z * (1 - h_tilde**2)                # (B, H)
    dr = (dh_tilde @ Wh[E:, :].T) * h_prev * r * (1 - r)     # (B, H)
    dz = dz                                                  # already computed
    # Gradients for Wz, Wr, Wh, bz, br, bh
    dWz = concat.T @ dz
    dWr = concat.T @ dr
    dWh = concat_r.T @ dh_tilde
    dbz = dz.sum(axis=0)
    dbr = dr.sum(axis=0)
    dbh = dh_tilde.sum(axis=0)
    # Gradients w.r.t. concat and concat_r
    dconcat = dz @ Wz.T + dr @ Wr.T
    dconcat_r = dh_tilde @ Wh.T
    # Split gradients
    dx_emb = dconcat[:, :E] + dconcat_r[:, :E]
    dh_prev = dconcat[:, E:] + dconcat_r[:, E:] * r
    return dx_emb, dh_prev, dWz, dWr, dWh, dbz, dbr, dbh

def softmax_cross_entropy(logits, y):
    # logits: (B, C), y: (B,)
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(len(y)), y] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(len(y)), y] -= 1.0
    grad /= len(y)
    return loss, grad

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 16 and C == 65

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N = X_bytes.shape[0]

    # Split: last 20% for validation (tuning)
    val_size = int(N * VAL_FRACTION)
    train_size = N - val_size
    idx = np.arange(N)
    # No shuffling for the split: last 20% in file order
    train_idx = idx[:train_size]
    val_idx = idx[train_size:]

    X_train, y_train = X_bytes[train_idx], y[train_idx]
    X_val, y_val = X_bytes[val_idx], y[val_idx]

    rng = np.random.default_rng(SEED)

    # Parameter initialization
    E, H = EMBED_DIM, HIDDEN_DIM
    scale = math.sqrt(6.0 / (E + H))
    Wz = rng.uniform(-scale, scale, (E + H, H)).astype(np.float32)
    Wr = rng.uniform(-scale, scale, (E + H, H)).astype(np.float32)
    Wh = rng.uniform(-scale, scale, (E + H, H)).astype(np.float32)
    bz = np.zeros(H, np.float32)
    br = np.zeros(H, np.float32)
    bh = np.zeros(H, np.float32)
    scale_out = math.sqrt(6.0 / H)
    W_out = rng.uniform(-scale_out, scale_out, (H, C)).astype(np.float32)
    b_out = np.zeros(C, np.float32)
    embed = rng.uniform(-0.1, 0.1, (256, E)).astype(np.float32)

    params = [Wz, Wr, Wh, bz, br, bh, W_out, b_out, embed]
    param_names = ["Wz", "Wr", "Wh", "bz", "br", "bh", "W_out", "b_out", "embed"]

    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    best_val_acc = -1.0
    best_epoch = 0
    best_params = None

    for epoch in range(1, MAX_EPOCHS + 1):
        # Training
        order = rng.permutation(train_size)
        for s in range(0, train_size, BATCH):
            batch_idx = order[s:s+BATCH]
            xb = X_train[batch_idx]  # (B, 16)
            yb = y_train[batch_idx]
            B = xb.shape[0]

            # Forward pass through time
            h = np.zeros((B, H), np.float32)
            caches = []
            for step in range(d):
                x_emb = embed[xb[:, step]]  # (B, E)
                h, cache = gru_forward(x_emb, h, Wz, Wr, Wh, bz, br, bh)
                caches.append(cache)
            # Output layer
            logits = h @ W_out + b_out  # (B, C)
            loss, dlogits = softmax_cross_entropy(logits, yb)

            # Backward pass
            dh = dlogits @ W_out.T  # (B, H)
            dW_out = h.T @ dlogits
            db_out = dlogits.sum(axis=0)

            dWz = np.zeros_like(Wz)
            dWr = np.zeros_like(Wr)
            dWh = np.zeros_like(Wh)
            dbz = np.zeros_like(bz)
            dbr = np.zeros_like(br)
            dbh = np.zeros_like(bh)
            dembed = np.zeros_like(embed)

            for step in reversed(range(d)):
                cache = caches[step]
                dx_emb, dh, dWz_step, dWr_step, dWh_step, dbz_step, dbr_step, dbh_step = \
                    gru_backward(dh, cache, Wz, Wr, Wh)
                dWz += dWz_step
                dWr += dWr_step
                dWh += dWh_step
                dbz += dbz_step
                dbr += dbr_step
                dbh += dbh_step
                # Accumulate embedding gradients
                xb_step = xb[:, step]
                for i in range(B):
                    dembed[xb_step[i]] += dx_emb[i]

            # L2 regularization (small)
            l2 = 1e-5
            grads = [dWz + l2*Wz, dWr + l2*Wr, dWh + l2*Wh, dbz, dbr, dbh, dW_out + l2*W_out, db_out, dembed]

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * g * g
                m_hat = m[i] / (1 - beta1**t)
                v_hat = v[i] / (1 - beta2**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

        # Validation
        val_B = val_idx.shape[0]
        h_val = np.zeros((val_B, H), np.float32)
        for step in range(d):
            x_emb = embed[X_val[:, step]]
            h_val, _ = gru_forward(x_emb, h_val, Wz, Wr, Wh, bz, br, bh)
        logits_val = h_val @ W_out + b_out
        pred_val = logits_val.argmax(axis=1)
        val_acc = (pred_val == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_params = [p.copy() for p in params]
        # Early stopping if no improvement for 10 epochs? Not required.

    # Retrain on full data for best_epoch epochs
    if best_params is None:
        best_params = params
    else:
        # Reset to initial initialization and train for best_epoch epochs
        rng = np.random.default_rng(SEED)
        Wz = rng.uniform(-scale, scale, (E + H, H)).astype(np.float32)
        Wr = rng.uniform(-scale, scale, (E + H, H)).astype(np.float32)
        Wh = rng.uniform(-scale, scale, (E + H, H)).astype(np.float32)
        bz = np.zeros(H, np.float32)
        br = np.zeros(H, np.float32)
        bh = np.zeros(H, np.float32)
        W_out = rng.uniform(-scale_out, scale_out, (H, C)).astype(np.float32)
        b_out = np.zeros(C, np.float32)
        embed = rng.uniform(-0.1, 0.1, (256, E)).astype(np.float32)
        params = [Wz, Wr, Wh, bz, br, bh, W_out, b_out, embed]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        t = 0

        for epoch in range(1, best_epoch + 1):
            order = rng.permutation(N)
            for s in range(0, N, BATCH):
                batch_idx = order[s:s+BATCH]
                xb = X_bytes[batch_idx]
                yb = y[batch_idx]
                B = xb.shape[0]

                h = np.zeros((B, H), np.float32)
                caches = []
                for step in range(d):
                    x_emb = embed[xb[:, step]]
                    h, cache = gru_forward(x_emb, h, Wz, Wr, Wh, bz, br, bh)
                    caches.append(cache)
                logits = h @ W_out + b_out
                loss, dlogits = softmax_cross_entropy(logits, yb)

                dh = dlogits @ W_out.T
                dW_out = h.T @ dlogits
                db_out = dlogits.sum(axis=0)

                dWz = np.zeros_like(Wz)
                dWr = np.zeros_like(Wr)
                dWh = np.zeros_like(Wh)
                dbz = np.zeros_like(bz)
                dbr = np.zeros_like(br)
                dbh = np.zeros_like(bh)
                dembed = np.zeros_like(embed)

                for step in reversed(range(d)):
                    cache = caches[step]
                    dx_emb, dh, dWz_step, dWr_step, dWh_step, dbz_step, dbr_step, dbh_step = \
                        gru_backward(dh, cache, Wz, Wr, Wh)
                    dWz += dWz_step
                    dWr += dWr_step
                    dWh += dWh_step
                    dbz += dbz_step
                    dbr += dbr_step
                    dbh += dbh_step
                    xb_step = xb[:, step]
                    for i in range(B):
                        dembed[xb_step[i]] += dx_emb[i]

                l2 = 1e-5
                grads = [dWz + l2*Wz, dWr + l2*Wr, dWh + l2*Wh, dbz, dbr, dbh, dW_out + l2*W_out, db_out, dembed]
                t += 1
                for i, (p, g) in enumerate(zip(params, grads)):
                    m[i] = beta1 * m[i] + (1 - beta1) * g
                    v[i] = beta2 * v[i] + (1 - beta2) * g * g
                    m_hat = m[i] / (1 - beta1**t)
                    v_hat = v[i] / (1 - beta2**t)
                    p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights
    Wz, Wr, Wh, bz, br, bh, W_out, b_out, embed = params
    header = struct.pack("<5i", MAGIC, d, E, H, C)
    # embeddings: 256 * E floats
    embed_bytes = embed.astype("<f4").tobytes()
    # GRU weights: each (E+H, H) row-major
    gru_bytes = b""
    for W in (Wz, Wr, Wh):
        gru_bytes += W.astype("<f4").tobytes()
    for b in (bz, br, bh):
        gru_bytes += b.astype("<f4").tobytes()
    # Output layer
    out_bytes = W_out.astype("<f4").tobytes() + b_out.astype("<f4").tobytes()

    out = header + embed_bytes + gru_bytes + out_bytes
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-gru inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index 0..64). */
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hd = (int32_t *)wbuf;
    if (hd[0] != 0x47525547) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }

    size_t expected = 20
        + (size_t)256 * E * 4
        + 3 * (size_t)(E + H) * H * 4
        + 3 * (size_t)H * 4
        + (size_t)H * C * 4
        + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: got %ld, expected %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *embed = p; p += 256 * E;
    const float *Wz = p; p += (E + H) * H;
    const float *Wr = p; p += (E + H) * H;
    const float *Wh = p; p += (E + H) * H;
    const float *bz = p; p += H;
    const float *br = p; p += H;
    const float *bh = p; p += H;
    const float *W_out = p; p += H * C;
    const float *b_out = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *h_next = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *concat = malloc((E + H) * sizeof(float));
    float *concat_r = malloc((E + H) * sizeof(float));
    float *z = malloc(H * sizeof(float));
    float *r = malloc(H * sizeof(float));
    float *h_tilde = malloc(H * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            const float *emb = embed + xi[step] * E;
            // concat = [emb; h]
            memcpy(concat, emb, E * sizeof(float));
            memcpy(concat + E, h, H * sizeof(float));
            // z = sigmoid(concat * Wz + bz)
            for (int j = 0; j < H; j++) {
                float sum = bz[j];
                for (int k2 = 0; k2 < E + H; k2++) sum += concat[k2] * Wz[k2 * H + j];
                z[j] = sigmoid(sum);
            }
            // r = sigmoid(concat * Wr + br)
            for (int j = 0; j < H; j++) {
                float sum = br[j];
                for (int k2 = 0; k2 < E + H; k2++) sum += concat[k2] * Wr[k2 * H + j];
                r[j] = sigmoid(sum);
            }
            // concat_r = [emb; r * h]
            memcpy(concat_r, emb, E * sizeof(float));
            for (int j = 0; j < H; j++) concat_r[E + j] = r[j] * h[j];
            // h_tilde = tanh(concat_r * Wh + bh)
            for (int j = 0; j < H; j++) {
                float sum = bh[j];
                for (int k2 = 0; k2 < E + H; k2++) sum += concat_r[k2] * Wh[k2 * H + j];
                h_tilde[j] = tanh_f(sum);
            }
            // h_next = (1 - z) * h + z * h_tilde
            for (int j = 0; j < H; j++) h_next[j] = (1.0f - z[j]) * h[j] + z[j] * h_tilde[j];
            memcpy(h, h_next, H * sizeof(float));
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