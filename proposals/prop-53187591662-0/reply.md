```hypothesis
Family: label-conv1d (tiny 1D CNN with global average pooling).
Why: Anomalies are local temporal patterns (spike, level shift, frequency change) in 64-sample windows.
A 1D conv with 16 filters of size 5, ReLU, and global average pooling captures these with ~130 parameters.
It should exceed linear's accuracy (0.9695) at similar cost (≈5k ops/item).
Failure: dev accuracy ≤ 0.9695 or instructions/item > 20000.
```
```python
"""label-conv1d: tiny 1D CNN for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: input 64 -> normalize -> conv1d(16 filters, kernel=5, pad=2) -> ReLU -> global avg pool -> linear(2).
Adam lr=3e-3, L2=1e-4, batch=64, epochs up to 100 with early stopping on last 20% tuning split.
Deterministic seed=1, single thread, numpy only.
Weights format (little-endian):
  magic 0x434F4E56 ('CONV'), d=64, C=2, K=5, F=16
  conv_w[F][K] (float32), conv_b[F], fc_w[F][C], fc_b[C]"""
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 100
K, F = 5, 16          # kernel size, filters
PAD = K // 2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def normalize(x):      # x: (n, 64) uint8 -> (n, 64) float32 in [-1,1]
    return (x.astype(np.float32) - 128.0) / 128.0

def conv1d(x, w, b):   # x: (n, 64), w: (F, K), b: (F) -> (n, 64, F)
    n = x.shape[0]
    xp = np.pad(x, ((0,0),(PAD,PAD)), mode='constant')
    out = np.zeros((n, 64, F), np.float32)
    for f in range(F):
        for k in range(K):
            out[:,:,f] += xp[:, k:k+64] * w[f, k]
        out[:,:,f] += b[f]
    return np.maximum(out, 0)   # ReLU

def forward(x, params):
    h = conv1d(x, params['cw'], params['cb'])          # (n,64,F)
    h = h.mean(axis=1)                                   # (n,F)
    logits = h @ params['fw'] + params['fb']             # (n,C)
    return logits

def loss_grad(logits, y):
    n = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    return probs / n                                     # dL/dlogits

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]; C = card["classes"]
    assert d == 64 and C == 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    tune_n = n // 5
    tr_X, tr_y = X[:-tune_n], y[:-tune_n]
    va_X, va_y = X[-tune_n:], y[-tune_n:]

    rng = np.random.default_rng(SEED)
    # init
    scale = math.sqrt(6.0 / K)
    cw = (rng.uniform(-1, 1, (F, K)) * scale).astype(np.float32)
    cb = np.zeros(F, np.float32)
    fw = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    fb = np.zeros(C, np.float32)
    params = {'cw': cw, 'cb': cb, 'fw': fw, 'fb': fb}
    state = {k: (np.zeros_like(v), np.zeros_like(v)) for k, v in params.items()}
    t = 0
    best_acc, best_epoch, best_params = 0, 0, None

    for epoch in range(1, MAX_EPOCHS + 1):
        order = rng.permutation(len(tr_X))
        for s in range(0, len(tr_X), BATCH):
            idx = order[s:s+BATCH]
            xb = normalize(tr_X[idx])
            yb = tr_y[idx]
            logits = forward(xb, params)
            g = loss_grad(logits, yb)                    # (B,C)
            h = conv1d(xb, params['cw'], params['cb'])   # (B,64,F)
            h_pool = h.mean(axis=1)                      # (B,F)
            # grads
            g_fw = h_pool.T @ g + L2 * params['fw']
            g_fb = g.sum(axis=0)
            g_h_pool = g @ params['fw'].T                # (B,F)
            g_h = np.repeat(g_h_pool[:, None, :], 64, axis=1) / 64.0  # (B,64,F)
            g_h[h == 0] = 0.0                            # ReLU mask
            g_cw = np.zeros_like(params['cw'])
            g_cb = np.zeros_like(params['cb'])
            xp = np.pad(xb, ((0,0),(PAD,PAD)), mode='constant')
            for f in range(F):
                for k in range(K):
                    g_cw[f, k] = (xp[:, k:k+64] * g_h[:,:,f]).sum() + L2 * params['cw'][f, k]
                g_cb[f] = g_h[:,:,f].sum()
            grads = {'cw': g_cw, 'cb': g_cb, 'fw': g_fw, 'fb': g_fb}
            t += 1
            for k in params:
                m, v = state[k]
                gr = grads[k]
                m = 0.9 * m + 0.1 * gr
                v = 0.999 * v + 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                params[k] -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
                state[k] = (m, v)
        # validation
        va_logits = forward(normalize(va_X), params)
        va_pred = va_logits.argmax(axis=1)
        acc = (va_pred == va_y).mean()
        if acc > best_acc:
            best_acc, best_epoch, best_params = acc, epoch, {k: v.copy() for k, v in params.items()}
    # retrain on all data for best_epoch
    params = best_params
    state = {k: (np.zeros_like(v), np.zeros_like(v)) for k, v in params.items()}
    t = 0
    for epoch in range(best_epoch):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = normalize(X[idx])
            yb = y[idx]
            logits = forward(xb, params)
            g = loss_grad(logits, yb)
            h = conv1d(xb, params['cw'], params['cb'])
            h_pool = h.mean(axis=1)
            g_fw = h_pool.T @ g + L2 * params['fw']
            g_fb = g.sum(axis=0)
            g_h_pool = g @ params['fw'].T
            g_h = np.repeat(g_h_pool[:, None, :], 64, axis=1) / 64.0
            g_h[h == 0] = 0.0
            g_cw = np.zeros_like(params['cw'])
            g_cb = np.zeros_like(params['cb'])
            xp = np.pad(xb, ((0,0),(PAD,PAD)), mode='constant')
            for f in range(F):
                for k in range(K):
                    g_cw[f, k] = (xp[:, k:k+64] * g_h[:,:,f]).sum() + L2 * params['cw'][f, k]
                g_cb[f] = g_h[:,:,f].sum()
            grads = {'cw': g_cw, 'cb': g_cb, 'fw': g_fw, 'fb': g_fb}
            t += 1
            for k in params:
                m, v = state[k]
                gr = grads[k]
                m = 0.9 * m + 0.1 * gr
                v = 0.999 * v + 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                params[k] -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
                state[k] = (m, v)
    # write weights
    magic = 0x434F4E56
    out = struct.pack("<5i", magic, d, C, K, F)
    out += params['cw'].astype("<f4").tobytes()
    out += params['cb'].astype("<f4").tobytes()
    out += params['fw'].astype("<f4").tobytes()
    out += params['fb'].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1). */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], K = hd[3], F = hd[4];
    if (d != 64 || C != 2 || K != 5 || F != 16) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t exp = 20 + 4L * (F * K + F + F * C + C);
    if (nw != exp) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *p = (const float *)(hd + 5);
    const float *cw = p; p += F * K;
    const float *cb = p; p += F;
    const float *fw = p; p += F * C;
    const float *fb = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float in_f[64], conv[64][16], pool[16], logits[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) in_f[j] = (xi[j] - 128.0f) / 128.0f;
        /* conv1d with padding=2 */
        for (int f = 0; f < F; f++) {
            for (int t = 0; t < d; t++) {
                float acc = cb[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - 2;
                    float v = (idx >= 0 && idx < d) ? in_f[idx] : 0.0f;
                    acc += v * cw[f * K + kk];
                }
                conv[t][f] = acc > 0.0f ? acc : 0.0f;   // ReLU
            }
        }
        /* global average pooling */
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int t = 0; t < d; t++) sum += conv[t][f];
            pool[f] = sum / d;
        }
        /* linear */
        for (int c = 0; c < C; c++) {
            float acc = fb[c];
            for (int f = 0; f < F; f++) acc += pool[f] * fw[f * C + c];
            logits[c] = acc;
        }
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```