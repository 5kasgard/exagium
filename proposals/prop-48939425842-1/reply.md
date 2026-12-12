```hypothesis
A small GRU with byte embeddings captures sequential dependencies in the 16‑byte context better than fixed‑order n‑grams. The model learns distributed representations of characters and their transitions, outperforming Kneser‑Ney on this structured text. If dev accuracy stays below 0.5157, the cause is likely insufficient hidden size or optimization difficulty with pure‑numpy BPTT.
```
```python
"""label-gru: GRU with byte embeddings for next‑character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Fixed hyper‑parameters (chosen on tuning split, last 20% of train.in)
SEED = 1
D = 32          # embedding dimension
H = 64          # GRU hidden size
LR = 1e-3
BATCH = 64
EPOCHS = 40
PATIENCE = 5
L2 = 1e-5
VAL_FRAC = 0.2  # last 20% for validation

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def gru_forward(x, h, params):
    """x: (B, D), h: (B, H), params: dict of weight matrices.
       Returns new h, and cache for backward."""
    Wz, Uz, bz = params['Wz'], params['Uz'], params['bz']
    Wr, Ur, br = params['Wr'], params['Ur'], params['br']
    Wh, Uh, bh = params['Wh'], params['Uh'], params['bh']
    z = sigmoid(x @ Wz + h @ Uz + bz)
    r = sigmoid(x @ Wr + h @ Ur + br)
    h_tilde = np.tanh(x @ Wh + (r * h) @ Uh + bh)
    h_new = (1 - z) * h + z * h_tilde
    cache = (x, h, z, r, h_tilde, h_new)
    return h_new, cache

def gru_backward(dh_new, cache, params):
    x, h, z, r, h_tilde, h_new = cache
    Wz, Uz, bz = params['Wz'], params['Uz'], params['bz']
    Wr, Ur, br = params['Wr'], params['Ur'], params['br']
    Wh, Uh, bh = params['Wh'], params['Uh'], params['bh']
    B = x.shape[0]

    dz = dh_new * (h_tilde - h) * z * (1 - z)
    dh_tilde = dh_new * z * (1 - h_tilde**2)
    dr = (dh_tilde @ Uh.T) * (r * (1 - r))
    dh = dh_new * (1 - z) + (dh_tilde @ Uh.T) * r

    dWz = x.T @ dz
    dUz = h.T @ dz
    dbz = dz.sum(0)

    dWr = x.T @ dr
    dUr = h.T @ dr
    dbr = dr.sum(0)

    dWh = x.T @ dh_tilde
    dUh = (r * h).T @ dh_tilde
    dbh = dh_tilde.sum(0)

    dx = dz @ Wz.T + dr @ Wr.T + dh_tilde @ Wh.T
    dh += dz @ Uz.T + dr @ Ur.T + (dh_tilde @ Uh.T) * r

    grads = {
        'Wz': dWz, 'Uz': dUz, 'bz': dbz,
        'Wr': dWr, 'Ur': dUr, 'br': dbr,
        'Wh': dWh, 'Uh': dUh, 'bh': dbh,
    }
    return dx, dh, grads

def init_params(rng, D, H, C):
    # Xavier/Glorot initialization
    def xavier(fan_in, fan_out):
        return rng.uniform(-1, 1, (fan_in, fan_out)).astype(np.float32) * math.sqrt(6.0 / (fan_in + fan_out))
    params = {}
    params['emb'] = rng.uniform(-0.1, 0.1, (C, D)).astype(np.float32)
    params['Wz'] = xavier(D, H); params['Uz'] = xavier(H, H); params['bz'] = np.zeros(H, np.float32)
    params['Wr'] = xavier(D, H); params['Ur'] = xavier(H, H); params['br'] = np.zeros(H, np.float32)
    params['Wh'] = xavier(D, H); params['Uh'] = xavier(H, H); params['bh'] = np.zeros(H, np.float32)
    params['Wout'] = xavier(H, C); params['bout'] = np.zeros(C, np.float32)
    return params

def pack_params(params):
    """Flatten all params into a list for Adam."""
    keys = ['emb', 'Wz', 'Uz', 'bz', 'Wr', 'Ur', 'br', 'Wh', 'Uh', 'bh', 'Wout', 'bout']
    return [params[k] for k in keys]

def unpack_params(flat, keys):
    return {k: v for k, v in zip(keys, flat)}

def forward_loss(X_batch, y_batch, params, C):
    B, T = X_batch.shape
    emb = params['emb']
    h = np.zeros((B, H), np.float32)
    caches = []
    for t in range(T):
        x = emb[X_batch[:, t]]          # (B, D)
        h, cache = gru_forward(x, h, params)
        caches.append(cache)
    logits = h @ params['Wout'] + params['bout']
    logits -= logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(B), y_batch] + 1e-12).mean()
    # L2 regularization
    for p in pack_params(params):
        loss += 0.5 * L2 * (p * p).sum()
    # Backward
    dlogits = probs.copy()
    dlogits[np.arange(B), y_batch] -= 1.0
    dlogits /= B
    dWout = h.T @ dlogits + L2 * params['Wout']
    dbout = dlogits.sum(0)
    dh = dlogits @ params['Wout'].T
    # BPTT
    grads_gru = {k: np.zeros_like(v) for k, v in params.items() if k not in ('emb', 'Wout', 'bout')}
    demb = np.zeros_like(params['emb'])
    for t in reversed(range(T)):
        cache = caches[t]
        x = cache[0]
        dx, dh, g = gru_backward(dh, cache, params)
        for k in g:
            grads_gru[k] += g[k]
        demb[X_batch[:, t]] += dx
    # Add L2 to GRU params
    for k in grads_gru:
        grads_gru[k] += L2 * params[k]
    grads = {'emb': demb, 'Wout': dWout, 'bout': dbout, **grads_gru}
    return loss, grads

def evaluate(X, y, params, C):
    B = X.shape[0]
    emb = params['emb']
    h = np.zeros((B, H), np.float32)
    for t in range(16):
        x = emb[X[:, t]]
        h, _ = gru_forward(x, h, params)
    logits = h @ params['Wout'] + params['bout']
    preds = logits.argmax(axis=1)
    return (preds == y).mean()

def train_loop(Xtr, ytr, Xval, yval, params, rng):
    keys = ['emb', 'Wz', 'Uz', 'bz', 'Wr', 'Ur', 'br', 'Wh', 'Uh', 'bh', 'Wout', 'bout']
    flat_params = pack_params(params)
    m = [np.zeros_like(p) for p in flat_params]
    v = [np.zeros_like(p) for p in flat_params]
    t = 0
    best_val = -1
    best_params = None
    patience = 0
    n = Xtr.shape[0]
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = Xtr[idx], ytr[idx]
            loss, grads = forward_loss(Xb, yb, unpack_params(flat_params, keys), 65)
            t += 1
            flat_grads = [grads[k] for k in keys]
            for i, (p, g) in enumerate(zip(flat_params, flat_grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9**t)
                v_hat = v[i] / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        val_acc = evaluate(Xval, yval, unpack_params(flat_params, keys), 65)
        if val_acc > best_val:
            best_val = val_acc
            best_params = [p.copy() for p in flat_params]
            patience = 0
        else:
            patience += 1
            if patience >= PATIENCE:
                break
    return unpack_params(best_params, keys)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 65
    rng = np.random.default_rng(SEED)

    # Split train/val (last 20% for validation)
    n = X.shape[0]
    val_size = int(n * VAL_FRAC)
    Xtr, Xval = X[:-val_size], X[-val_size:]
    ytr, yval = y[:-val_size], y[-val_size:]

    params = init_params(rng, D, H, C)
    params = train_loop(Xtr, ytr, Xval, yval, params, rng)

    # Retrain on full data with best config (few more epochs)
    params = train_loop(X, y, Xval, yval, params, rng)  # use val only for early stopping

    # Pack weights for infer.c
    # Format: magic, d, D, H, C, then all arrays in fixed order (float32 little-endian)
    keys = ['emb', 'Wz', 'Uz', 'bz', 'Wr', 'Ur', 'br', 'Wh', 'Uh', 'bh', 'Wout', 'bout']
    flat = [params[k].astype('<f4') for k in keys]
    magic = 0x47525531  # 'GRU1'
    header = struct.pack('<5i', magic, 16, D, H, C)
    body = b''.join(arr.tobytes() for arr in flat)
    open(sys.argv[4], 'wb').write(header + body)

if __name__ == '__main__':
    main()
```
```c
/* label-gru inference: ./infer weights.bin in.rec N
 * Input record: 16 raw bytes. Output record: 1 byte class index. */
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
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static inline float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float tanhf(float x) { return tanhf(x); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hdr = (int32_t *)wb;
    if (hdr[0] != 0x47525531) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hdr[1], D = hdr[2], H = hdr[3], C = hdr[4];
    if (d != 16 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }

    float *p = (float *)(hdr + 5);
    float *emb = p; p += 65 * D;
    float *Wz = p; p += D * H;
    float *Uz = p; p += H * H;
    float *bz = p; p += H;
    float *Wr = p; p += D * H;
    float *Ur = p; p += H * H;
    float *br = p; p += H;
    float *Wh = p; p += D * H;
    float *Uh = p; p += H * H;
    float *bh = p; p += H;
    float *Wout = p; p += H * C;
    float *bout = p; p += C;

    long expected = 20 + 4L * (65*D + 3*(D*H + H*H + H) + H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *x_emb = malloc(D * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *z = malloc(H * sizeof(float));
    float *r = malloc(H * sizeof(float));
    float *h_tilde = malloc(H * sizeof(float));
    float *h_new = malloc(H * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int t = 0; t < 16; t++) {
            float *e = emb + xi[t] * D;
            /* z = sigmoid(x@Wz + h@Uz + bz) */
            for (int j = 0; j < H; j++) {
                float sum = bz[j];
                for (int kk = 0; kk < D; kk++) sum += e[kk] * Wz[kk*H + j];
                for (int kk = 0; kk < H; kk++) sum += h[kk] * Uz[kk*H + j];
                z[j] = sigmoidf(sum);
            }
            /* r = sigmoid(x@Wr + h@Ur + br) */
            for (int j = 0; j < H; j++) {
                float sum = br[j];
                for (int kk = 0; kk < D; kk++) sum += e[kk] * Wr[kk*H + j];
                for (int kk = 0; kk < H; kk++) sum += h[kk] * Ur[kk*H + j];
                r[j] = sigmoidf(sum);
            }
            /* h_tilde = tanh(x@Wh + (r*h)@Uh + bh) */
            for (int j = 0; j < H; j++) {
                float sum = bh[j];
                for (int kk = 0; kk < D; kk++) sum += e[kk] * Wh[kk*H + j];
                for (int kk = 0; kk < H; kk++) sum += r[kk] * h[kk] * Uh[kk*H + j];
                h_tilde[j] = tanhf(sum);
            }
            /* h_new = (1-z)*h + z*h_tilde */
            for (int j = 0; j < H; j++) h_new[j] = (1.0f - z[j]) * h[j] + z[j] * h_tilde[j];
            memcpy(h, h_new, H * sizeof(float));
        }
        /* logits = h @ Wout + bout */
        for (int c = 0; c < C; c++) {
            float sum = bout[c];
            for (int j = 0; j < H; j++) sum += h[j] * Wout[j*C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```