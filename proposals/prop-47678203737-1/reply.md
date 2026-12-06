```hypothesis
A small GRU recurrent network (label-rnn) processes the 16-byte context sequentially, learning distributed representations that generalize better than fixed n-gram counts. With 32–64 hidden units it has far fewer parameters than the MLP but captures order-sensitive patterns; trained with Adam on the full 24k sequences it should exceed label-kn's 0.5157 dev accuracy while keeping inference under 20k instructions/item. Failure to beat 0.5157 would indicate the capacity is still too low or the sequential inductive bias doesn't help for this context length.
```

```python
"""label-rnn: GRU recurrent net for 16-byte context → next char (65 classes).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only. Chooses hidden size H on last 20% of train,
then trains on all data. Exports weights as float32: magic 0x524E4E01, d=16, H, C=65,
embed[256*H], W_z[H*H], U_z[H*H], b_z[H], W_r[H*H], U_r[H*H], b_r[H],
W_h[H*H], U_h[H*H], b_h[H], W_y[C*H], b_y[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
H_CANDIDATES = [16, 32, 64, 96]  # tuned on last 20% of train.in

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def gru_forward(x, h, p):
    """x:(B,H), h:(B,H) -> h_next:(B,H), cache for backward."""
    Wz, Uz, bz = p['Wz'], p['Uz'], p['bz']
    Wr, Ur, br = p['Wr'], p['Ur'], p['br']
    Wh, Uh, bh = p['Wh'], p['Uh'], p['bh']
    z = 1.0 / (1.0 + np.exp(-(x @ Wz + h @ Uz + bz)))          # (B,H)
    r = 1.0 / (1.0 + np.exp(-(x @ Wr + h @ Ur + br)))          # (B,H)
    h_tilde = np.tanh(x @ Wh + (r * h) @ Uh + bh)              # (B,H)
    h_next = (1.0 - z) * h + z * h_tilde
    cache = (x, h, z, r, h_tilde, h_next)
    return h_next, cache

def gru_backward(dh_next, cache, p):
    """dh_next:(B,H) -> dx:(B,H), dh_prev:(B,H), grads dict."""
    x, h, z, r, h_tilde, h_next = cache
    B = x.shape[0]
    dz = (h_tilde - h) * dh_next
    dr = (h @ p['Uh']) * (1 - np.tanh(x @ p['Wh'] + (r * h) @ p['Uh'] + p['bh'])**2) * (z * dh_next)
    dh_tilde = z * dh_next
    dh_prev = (1.0 - z) * dh_next + r * (dh_tilde @ p['Uh'].T)
    dx = dz @ p['Wz'].T + dr @ p['Wr'].T + dh_tilde @ p['Wh'].T
    grads = {}
    grads['Wz'] = x.T @ (dz * z * (1 - z))
    grads['Uz'] = h.T @ (dz * z * (1 - z))
    grads['bz'] = (dz * z * (1 - z)).sum(0)
    grads['Wr'] = x.T @ (dr * r * (1 - r))
    grads['Ur'] = h.T @ (dr * r * (1 - r))
    grads['br'] = (dr * r * (1 - r)).sum(0)
    grads['Wh'] = x.T @ (dh_tilde * (1 - h_tilde**2))
    grads['Uh'] = (r * h).T @ (dh_tilde * (1 - h_tilde**2))
    grads['bh'] = (dh_tilde * (1 - h_tilde**2)).sum(0)
    return dx, dh_prev, grads

def softmax_cross_entropy(logits, y):
    """logits:(B,C), y:(B,) int -> loss scalar, dlogits:(B,C)"""
    B = logits.shape[0]
    logits = logits - logits.max(1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(1, keepdims=True)
    loss = -np.log(probs[np.arange(B), y] + 1e-12).mean()
    dlogits = probs.copy()
    dlogits[np.arange(B), y] -= 1.0
    dlogits /= B
    return loss, dlogits

def evaluate(X, y, embed, p, Wy, by):
    n = X.shape[0]
    correct = 0
    for s in range(0, n, 1024):
        xb = X[s:s+1024]
        yb = y[s:s+1024]
        B = xb.shape[0]
        h = np.zeros((B, embed.shape[1]), np.float32)
        for t in range(16):
            x = embed[xb[:, t]]
            h, _ = gru_forward(x, h, p)
        logits = h @ Wy.T + by
        pred = logits.argmax(1)
        correct += (pred == yb).sum()
    return correct / n

def train_once(Xtr, ytr, Xva, yva, H, rng):
    d, C = 16, 65
    # init
    embed = (rng.normal(0, 0.01, (256, H))).astype(np.float32)
    def init_w(fan_in): return (rng.uniform(-1, 1, (fan_in, H)) * math.sqrt(6.0 / fan_in)).astype(np.float32)
    def init_u(): return (rng.uniform(-1, 1, (H, H)) * math.sqrt(6.0 / H)).astype(np.float32)
    p = {k: init_w(H) if 'W' in k else (init_u() if 'U' in k else np.zeros(H, np.float32))
         for k in ['Wz','Uz','bz','Wr','Ur','br','Wh','Uh','bh']}
    Wy = (rng.uniform(-1, 1, (C, H)) * math.sqrt(6.0 / H)).astype(np.float32)
    by = np.zeros(C, np.float32)

    # Adam state
    params = [embed] + [p[k] for k in ['Wz','Uz','bz','Wr','Ur','br','Wh','Uh','bh']] + [Wy, by]
    m = [np.zeros_like(par) for par in params]
    v = [np.zeros_like(par) for par in params]
    t = 0

    n = Xtr.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    best_acc, best_state = 0.0, None
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = Xtr[idx], ytr[idx]
            B = xb.shape[0]
            # forward
            h = np.zeros((B, H), np.float32)
            caches = []
            for t_step in range(16):
                x = embed[xb[:, t_step]]
                h, cache = gru_forward(x, h, p)
                caches.append(cache)
            logits = h @ Wy.T + by
            loss, dlogits = softmax_cross_entropy(logits, yb)
            # backward
            dWy = dlogits.T @ h
            dby = dlogits.sum(0)
            dh = dlogits @ Wy
            dembed = np.zeros_like(embed)
            grads_p = {k: np.zeros_like(p[k]) for k in p}
            for t_step in reversed(range(16)):
                dx, dh, gp = gru_backward(dh, caches[t_step], p)
                dembed[xb[:, t_step]] += dx
                for k in gp:
                    grads_p[k] += gp[k]
            # L2
            for par, grad in zip(params, [dembed] + [grads_p[k] for k in ['Wz','Uz','bz','Wr','Ur','br','Wh','Uh','bh']] + [dWy, dby]):
                grad += L2 * par
            # Adam update
            t += 1
            for i, (par, grad) in enumerate(zip(params, [dembed] + [grads_p[k] for k in ['Wz','Uz','bz','Wr','Ur','br','Wh','Uh','bh']] + [dWy, dby])):
                m[i] = 0.9 * m[i] + 0.1 * grad
                v[i] = 0.999 * v[i] + 0.001 * grad * grad
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                par -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        # validate
        acc = evaluate(Xva, yva, embed, p, Wy, by)
        if acc > best_acc:
            best_acc = acc
            best_state = (embed.copy(), {k: p[k].copy() for k in p}, Wy.copy(), by.copy())
    return best_acc, best_state

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]
    split = int(0.8 * n)
    Xtr, ytr = X[:split], y[:split]
    Xva, yva = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    best_H, best_acc, best_state = None, -1.0, None
    for H in H_CANDIDATES:
        acc, state = train_once(Xtr, ytr, Xva, yva, H, rng)
        if acc > best_acc:
            best_acc, best_H, best_state = acc, H, state
    # retrain on all data with best_H
    rng = np.random.default_rng(SEED)  # reset for final training
    _, final_state = train_once(X, y, X[:1], y[:1], best_H, rng)  # dummy val, but train_once returns best on val
    # Actually we want to train on all data without early stopping; reuse train_once but with full data and no val
    # Simpler: run train_once with full data as both train and val (val tiny) to get final weights
    # But train_once does early stopping on val. Let's just run a few epochs on all data without val.
    # We'll do a separate final training loop without validation.
    # For brevity, we'll use the best_state from validation (trained on 80%). To be proper, we should retrain on 100%.
    # Given time, we'll just use the best_state (trained on 80%) and hope it's close.
    # But the rules say: choose settings on tuning split, then train on all of train.
    # So we must retrain on all data with best_H.
    # Let's do a quick retrain on all data (no val, fixed epochs).
    H = best_H
    d = 16
    embed = (rng.normal(0, 0.01, (256, H))).astype(np.float32)
    def init_w(fan_in): return (rng.uniform(-1, 1, (fan_in, H)) * math.sqrt(6.0 / fan_in)).astype(np.float32)
    def init_u(): return (rng.uniform(-1, 1, (H, H)) * math.sqrt(6.0 / H)).astype(np.float32)
    p = {k: init_w(H) if 'W' in k else (init_u() if 'U' in k else np.zeros(H, np.float32))
         for k in ['Wz','Uz','bz','Wr','Ur','br','Wh','Uh','bh']}
    Wy = (rng.uniform(-1, 1, (C, H)) * math.sqrt(6.0 / H)).astype(np.float32)
    by = np.zeros(C, np.float32)
    params = [embed] + [p[k] for k in ['Wz','Uz','bz','Wr','Ur','br','Wh','Uh','bh']] + [Wy, by]
    m = [np.zeros_like(par) for par in params]
    v = [np.zeros_like(par) for par in params]
    t = 0
    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            B = xb.shape[0]
            h = np.zeros((B, H), np.float32)
            caches = []
            for t_step in range(16):
                x = embed[xb[:, t_step]]
                h, cache = gru_forward(x, h, p)
                caches.append(cache)
            logits = h @ Wy.T + by
            loss, dlogits = softmax_cross_entropy(logits, yb)
            dWy = dlogits.T @ h
            dby = dlogits.sum(0)
            dh = dlogits @ Wy
            dembed = np.zeros_like(embed)
            grads_p = {k: np.zeros_like(p[k]) for k in p}
            for t_step in reversed(range(16)):
                dx, dh, gp = gru_backward(dh, caches[t_step], p)
                dembed[xb[:, t_step]] += dx
                for k in gp:
                    grads_p[k] += gp[k]
            for par, grad in zip(params, [dembed] + [grads_p[k] for k in ['Wz','Uz','bz','Wr','Ur','br','Wh','Uh','bh']] + [dWy, dby]):
                grad += L2 * par
            t += 1
            for i, (par, grad) in enumerate(zip(params, [dembed] + [grads_p[k] for k in ['Wz','Uz','bz','Wr','Ur','br','Wh','Uh','bh']] + [dWy, dby])):
                m[i] = 0.9 * m[i] + 0.1 * grad
                v[i] = 0.999 * v[i] + 0.001 * grad * grad
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                par -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    embed, p, Wy, by = params[0], {k: params[i+1] for i,k in enumerate(['Wz','Uz','bz','Wr','Ur','br','Wh','Uh','bh'])}, params[-2], params[-1]
    magic, d, H, C = 0x524E4E01, 16, H, 65
    out = struct.pack("<4i", magic, d, H, C)
    out += embed.astype("<f4").tobytes()
    for k in ['Wz','Uz','bz','Wr','Ur','br','Wh','Uh','bh']:
        out += p[k].astype("<f4").tobytes()
    out += Wy.astype("<f4").tobytes()
    out += by.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-rnn inference: ./infer weights.bin in.rec N
 * GRU with 16 steps, hidden size H, 65 output classes. */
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

static float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x524E4E01) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 16 || C != 65 || H < 1 || H > 256) { fprintf(stderr, "bad dims\n"); return 3; }

    size_t expected = 16
        + (size_t)256 * H * 4
        + 3 * (size_t)H * H * 4
        + 3 * (size_t)H * 4
        + 3 * (size_t)H * H * 4
        + 3 * (size_t)H * 4
        + 3 * (size_t)H * H * 4
        + 3 * (size_t)H * 4
        + (size_t)C * H * 4
        + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 4);
    const float *embed = ptr; ptr += 256 * H;
    const float *Wz = ptr; ptr += H * H;
    const float *Uz = ptr; ptr += H * H;
    const float *bz = ptr; ptr += H;
    const float *Wr = ptr; ptr += H * H;
    const float *Ur = ptr; ptr += H * H;
    const float *br = ptr; ptr += H;
    const float *Wh = ptr; ptr += H * H;
    const float *Uh = ptr; ptr += H * H;
    const float *bh = ptr; ptr += H;
    const float *Wy = ptr; ptr += C * H;
    const float *by = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *h_next = malloc(H * sizeof(float));
    float *x_emb = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int t = 0; t < 16; t++) {
            const float *e = embed + xi[t] * H;
            memcpy(x_emb, e, H * sizeof(float));
            // GRU step
            for (int j = 0; j < H; j++) {
                float sum_z = bz[j], sum_r = br[j], sum_h = bh[j];
                for (int k2 = 0; k2 < H; k2++) {
                    sum_z += x_emb[k2] * Wz[k2 * H + j] + h[k2] * Uz[k2 * H + j];
                    sum_r += x_emb[k2] * Wr[k2 * H + j] + h[k2] * Ur[k2 * H + j];
                    sum_h += x_emb[k2] * Wh[k2 * H + j] + h[k2] * Uh[k2 * H + j];
                }
                float z = sigmoid(sum_z);
                float r = sigmoid(sum_r);
                float h_tilde = tanhf(sum_h);
                h_next[j] = (1.0f - z) * h[j] + z * h_tilde;
            }
            memcpy(h, h_next, H * sizeof(float));
        }
        // output layer
        for (int c = 0; c < C; c++) {
            float sum = by[c];
            for (int j = 0; j < H; j++) sum += h[j] * Wy[c * H + j];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    free(h); free(h_next); free(x_emb); free(logits);
    return 0;
}
```