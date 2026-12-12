```hypothesis
Family: label-gru (GRU with learned embeddings). The 16-byte context is a short character sequence; a small GRU can model sequential dependencies better than n-grams or fixed-window MLPs. We tune embedding size (16/32), hidden size (32/64), and learning rate on the last 20% of train.in, then train on all data. If dev accuracy does not exceed 0.5157 (label-kn) or inference cost exceeds label-gbdt, the approach fails.
```

```python
import json, math, struct, sys

import numpy as np

SEED = 1
# Hyperparameter search space (tuned on validation split)
EMBED_SIZES = [16, 32]
HIDDEN_SIZES = [32, 64]
LEARNING_RATES = [1e-3, 3e-3]
BATCH_SIZES = [32, 64]
MAX_EPOCHS = 20
VAL_FRACTION = 0.2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def gru_forward(params, x, h_prev):
    # x: (B, E), h_prev: (B, H)
    Wz, Uz, bz, Wr, Ur, br, Wh, Uh, bh = params[:9]
    z = 1.0 / (1.0 + np.exp(-(x @ Wz + h_prev @ Uz + bz)))
    r = 1.0 / (1.0 + np.exp(-(x @ Wr + h_prev @ Ur + br)))
    h_tilde = np.tanh(x @ Wh + (r * h_prev) @ Uh + bh)
    h = (1 - z) * h_prev + z * h_tilde
    return h, (x, h_prev, z, r, h_tilde)

def gru_backward(params, cache, dh_next):
    Wz, Uz, bz, Wr, Ur, br, Wh, Uh, bh = params[:9]
    x, h_prev, z, r, h_tilde = cache
    B = x.shape[0]
    dh = dh_next
    dz = dh * (h_tilde - h_prev)
    dr = dh * z * (1 - h_tilde**2) * (h_prev @ Uh.T)
    dh_tilde = dh * z * (1 - h_tilde**2)
    dh_prev = dh * (1 - z) + dr @ Ur.T + dh_tilde @ Uh.T * r

    dWz = x.T @ (dz * z * (1 - z))
    dUz = h_prev.T @ (dz * z * (1 - z))
    dbz = (dz * z * (1 - z)).sum(0)

    dWr = x.T @ (dr * r * (1 - r))
    dUr = h_prev.T @ (dr * r * (1 - r))
    dbr = (dr * r * (1 - r)).sum(0)

    dWh = x.T @ dh_tilde
    dUh = (r * h_prev).T @ dh_tilde
    dbh = dh_tilde.sum(0)

    dx = (dz * z * (1 - z)) @ Wz.T + (dr * r * (1 - r)) @ Wr.T + dh_tilde @ Wh.T
    return dx, dh_prev, [dWz, dUz, dbz, dWr, dUr, dbr, dWh, dUh, dbh]

def softmax_cross_entropy(logits, y):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(len(y)), y] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(len(y)), y] -= 1.0
    grad /= len(y)
    return loss, grad

def init_params(E, H, C, rng):
    scale = lambda n: rng.uniform(-1, 1, n).astype(np.float32) * np.sqrt(6.0 / n[0])
    embed = scale((65, E))
    Wz = scale((E, H)); Uz = scale((H, H)); bz = np.zeros(H, np.float32)
    Wr = scale((E, H)); Ur = scale((H, H)); br = np.zeros(H, np.float32)
    Wh = scale((E, H)); Uh = scale((H, H)); bh = np.zeros(H, np.float32)
    Wout = scale((H, C)); bout = np.zeros(C, np.float32)
    return [embed, Wz, Uz, bz, Wr, Ur, br, Wh, Uh, bh, Wout, bout]

def pack_params(params):
    # params list order: embed, Wz, Uz, bz, Wr, Ur, br, Wh, Uh, bh, Wout, bout
    out = b""
    for p in params:
        out += p.astype("<f4").tobytes()
    return out

def unpack_params(blob, E, H, C):
    idx = 0
    sizes = [(65, E), (E, H), (H, H), (H,), (E, H), (H, H), (H,), (E, H), (H, H), (H,), (H, C), (C,)]
    params = []
    for shape in sizes:
        n = int(np.prod(shape))
        arr = np.frombuffer(blob[idx:idx + n * 4], dtype=np.float32).reshape(shape)
        params.append(arr)
        idx += n * 4
    return params

def train_epoch(X, y, params, opt_state, lr, batch_size, rng):
    n = X.shape[0]
    order = rng.permutation(n)
    total_loss = 0.0
    for s in range(0, n, batch_size):
        idx = order[s:s + batch_size]
        xb = X[idx]  # (B, 16)
        yb = y[idx]
        B = xb.shape[0]
        embed, Wz, Uz, bz, Wr, Ur, br, Wh, Uh, bh, Wout, bout = params
        # Forward
        h = np.zeros((B, H), np.float32)
        caches = []
        for t in range(16):
            x_emb = embed[xb[:, t]]  # (B, E)
            h, cache = gru_forward([Wz, Uz, bz, Wr, Ur, br, Wh, Uh, bh], x_emb, h)
            caches.append((x_emb, cache))
        logits = h @ Wout + bout
        loss, dlogits = softmax_cross_entropy(logits, yb)
        total_loss += loss * B
        # Backward
        dh = dlogits @ Wout.T
        dWout = h.T @ dlogits
        dbout = dlogits.sum(0)
        dWz = dUz = dbz = dWr = dUr = dbr = dWh = dUh = dbh = 0
        dembed = np.zeros_like(embed)
        for t in reversed(range(16)):
            x_emb, cache = caches[t]
            dx, dh, grads = gru_backward([Wz, Uz, bz, Wr, Ur, br, Wh, Uh, bh], cache, dh)
            dWz += grads[0]; dUz += grads[1]; dbz += grads[2]
            dWr += grads[3]; dUr += grads[4]; dbr += grads[5]
            dWh += grads[6]; dUh += grads[7]; dbh += grads[8]
            dembed[xb[:, t]] += dx
        grads_all = [dembed, dWz, dUz, dbz, dWr, dUr, dbr, dWh, dUh, dbh, dWout, dbout]
        # Adam update
        for i, (p, g) in enumerate(zip(params, grads_all)):
            m, v = opt_state[i]
            m *= 0.9; m += 0.1 * g
            v *= 0.999; v += 0.001 * g * g
            m_hat = m / (1 - 0.9 ** opt_state[-1][0])
            v_hat = v / (1 - 0.999 ** opt_state[-1][0])
            p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        opt_state[-1][0] += 1  # step counter
    return total_loss / n

def evaluate(X, y, params):
    embed, Wz, Uz, bz, Wr, Ur, br, Wh, Uh, bh, Wout, bout = params
    n = X.shape[0]
    correct = 0
    for s in range(0, n, 256):
        xb = X[s:s+256]; yb = y[s:s+256]
        B = xb.shape[0]
        h = np.zeros((B, H), np.float32)
        for t in range(16):
            x_emb = embed[xb[:, t]]
            h, _ = gru_forward([Wz, Uz, bz, Wr, Ur, br, Wh, Uh, bh], x_emb, h)
        logits = h @ Wout + bout
        pred = logits.argmax(1)
        correct += (pred == yb).sum()
    return correct / n

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 65
    n = X.shape[0]
    val_size = int(n * VAL_FRACTION)
    train_X, val_X = X[:-val_size], X[-val_size:]
    train_y, val_y = y[:-val_size], y[-val_size:]

    rng = np.random.default_rng(SEED)
    best_acc = -1
    best_params = None
    best_config = None

    for E in EMBED_SIZES:
        for H in HIDDEN_SIZES:
            for lr in LEARNING_RATES:
                for batch in BATCH_SIZES:
                    rng_config = np.random.default_rng(SEED)
                    params = init_params(E, H, C, rng_config)
                    opt_state = [(np.zeros_like(p), np.zeros_like(p)) for p in params] + [[0]]  # last is step counter
                    for epoch in range(MAX_EPOCHS):
                        train_epoch(train_X, train_y, params, opt_state, lr, batch, rng_config)
                    acc = evaluate(val_X, val_y, params)
                    if acc > best_acc:
                        best_acc = acc
                        best_params = [p.copy() for p in params]
                        best_config = (E, H, lr, batch)
                        print(f"New best: E={E} H={H} lr={lr} batch={batch} val_acc={acc:.4f}", file=sys.stderr)

    # Retrain on full data with best config
    E, H, lr, batch = best_config
    rng_full = np.random.default_rng(SEED)
    params = init_params(E, H, C, rng_full)
    opt_state = [(np.zeros_like(p), np.zeros_like(p)) for p in params] + [[0]]
    for epoch in range(MAX_EPOCHS):
        train_epoch(X, y, params, opt_state, lr, batch, rng_full)

    # Pack weights: magic, d=16, E, H, C, then parameter blobs
    magic = 0x47525531  # GRU1
    header = struct.pack("<5i", magic, 16, E, H, C)
    blob = pack_params(params)
    open(sys.argv[4], "wb").write(header + blob)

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
    if (nw < 20 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E < 1 || H < 1 || C < 1 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }

    float *p = (float *)(hd + 5);
    float *embed = p; p += 65 * E;
    float *Wz = p; p += E * H;
    float *Uz = p; p += H * H;
    float *bz = p; p += H;
    float *Wr = p; p += E * H;
    float *Ur = p; p += H * H;
    float *br = p; p += H;
    float *Wh = p; p += E * H;
    float *Uh = p; p += H * H;
    float *bh = p; p += H;
    float *Wout = p; p += H * C;
    float *bout = p; p += C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *x_emb = malloc(E * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *z = malloc(H * sizeof(float));
    float *r = malloc(H * sizeof(float));
    float *h_tilde = malloc(H * sizeof(float));
    float *h_new = malloc(H * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int t = 0; t < 16; t++) {
            unsigned char c = xi[t];
            const float *e = embed + c * E;
            memcpy(x_emb, e, E * sizeof(float));
            // GRU step
            for (int j = 0; j < H; j++) {
                float sum_z = bz[j], sum_r = br[j], sum_h = bh[j];
                for (int k2 = 0; k2 < E; k2++) {
                    sum_z += x_emb[k2] * Wz[k2 * H + j];
                    sum_r += x_emb[k2] * Wr[k2 * H + j];
                    sum_h += x_emb[k2] * Wh[k2 * H + j];
                }
                for (int k2 = 0; k2 < H; k2++) {
                    sum_z += h[k2] * Uz[k2 * H + j];
                    sum_r += h[k2] * Ur[k2 * H + j];
                    sum_h += r[k2] * h[k2] * Uh[k2 * H + j]; // r will be computed after sum_r
                }
                z[j] = sigmoid(sum_z);
                r[j] = sigmoid(sum_r);
                // recompute sum_h with correct r
                sum_h = bh[j];
                for (int k2 = 0; k2 < E; k2++) sum_h += x_emb[k2] * Wh[k2 * H + j];
                for (int k2 = 0; k2 < H; k2++) sum_h += r[k2] * h[k2] * Uh[k2 * H + j];
                h_tilde[j] = tanh_f(sum_h);
                h_new[j] = (1.0f - z[j]) * h[j] + z[j] * h_tilde[j];
            }
            memcpy(h, h_new, H * sizeof(float));
        }
        // Output layer
        for (int c = 0; c < C; c++) {
            float sum = bout[c];
            for (int j = 0; j < H; j++) sum += h[j] * Wout[j * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```