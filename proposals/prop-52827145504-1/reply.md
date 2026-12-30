```hypothesis
Family: conv1d-pool. Per-position z-scoring + 1D conv (kernel=3, K filters, ReLU) + dual global pooling (max+avg) + linear. Captures transient spikes (max pool) and sustained shifts (avg pool) in sinusoidal windows. Should beat label-linear (0.9695) by modeling local temporal patterns. Failure: dev accuracy ≤0.97 or inference cost >20k instructions/item.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR, L2, BATCH, EPOCHS = 3e-3, 1e-4, 64, 30
K_CANDIDATES = [8, 16, 32]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def zscore(X, mean, std):
    return (X - mean) / (std + 1e-8)

def im2col(X, kernel=3):
    # X: (B, L) -> (B*L, kernel) with zero padding
    B, L = X.shape
    Xpad = np.pad(X, ((0,0),(1,1)), mode='constant')
    cols = np.lib.stride_tricks.as_strided(
        Xpad, shape=(B, L, kernel), strides=(Xpad.strides[0], Xpad.strides[1], Xpad.strides[1])
    )
    return cols.reshape(B*L, kernel)

def forward(X, mean, std, Wc, bc, Wf, bf, K):
    # X: (B, 64) uint8 -> float
    Xf = X.astype(np.float32)
    Xn = zscore(Xf, mean, std)  # (B, 64)
    cols = im2col(Xn)           # (B*64, 3)
    conv = cols @ Wc.T + bc     # (B*64, K)
    conv = conv.reshape(X.shape[0], 64, K)
    h = np.maximum(conv, 0)     # ReLU
    max_pool = h.max(axis=1)    # (B, K)
    avg_pool = h.mean(axis=1)   # (B, K)
    pool = np.concatenate([max_pool, avg_pool], axis=1)  # (B, 2K)
    logits = pool @ Wf.T + bf   # (B, 2)
    return logits, (Xn, cols, h, pool)

def backward(dlogits, cache, Wf, K, B, L2):
    Xn, cols, h, pool = cache
    # dpool = dlogits @ Wf  (B, 2K)
    dpool = dlogits @ Wf
    dmax = dpool[:, :K]
    davg = dpool[:, K:]
    # back through pooling
    dh = np.zeros_like(h)
    # max pool gradient: route to max positions
    max_idx = h.argmax(axis=1)  # (B, K)
    for b in range(h.shape[0]):
        for k in range(K):
            dh[b, max_idx[b, k], k] += dmax[b, k]
    # avg pool gradient: distribute evenly
    dh += davg[:, None, :] / h.shape[1]
    # ReLU gradient
    dh[h == 0] = 0
    # conv gradient
    dh_flat = dh.reshape(-1, K)  # (B*64, K)
    dWc = dh_flat.T @ cols + L2 * Wc  # (K, 3)
    dbc = dh_flat.sum(axis=0)
    return dWc, dbc

def train_model(Xtr, ytr, Xval, yval, K, seed):
    rng = np.random.default_rng(seed)
    n, d = Xtr.shape
    C = 2
    # init
    Wc = (rng.uniform(-1, 1, (K, 3)) * math.sqrt(6.0 / 3)).astype(np.float32)
    bc = np.zeros(K, np.float32)
    Wf = (rng.uniform(-1, 1, (C, 2*K)) * math.sqrt(6.0 / (2*K))).astype(np.float32)
    bf = np.zeros(C, np.float32)
    # Adam state
    params = [Wc, bc, Wf, bf]
    ms = [np.zeros_like(p) for p in params]
    vs = [np.zeros_like(p) for p in params]
    t = 0
    best_acc = 0
    best_params = None
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = Xtr[idx], ytr[idx]
            B = len(yb)
            logits, cache = forward(xb, mean, std, Wc, bc, Wf, bf, K)
            # softmax + cross-entropy grad
            logits -= logits.max(axis=1, keepdims=True)
            exp = np.exp(logits)
            probs = exp / exp.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            dlogits = probs / B
            # backward
            dWc, dbc = backward(dlogits, cache, Wf, K, B, L2)
            # fc gradients
            _, _, _, pool = cache
            dWf = dlogits.T @ pool + L2 * Wf
            dbf = dlogits.sum(axis=0)
            grads = [dWc, dbc, dWf, dbf]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                ms[i] = 0.9 * ms[i] + 0.1 * gr
                vs[i] = 0.999 * vs[i] + 0.001 * gr * gr
                m_hat = ms[i] / (1 - 0.9**t)
                v_hat = vs[i] / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        # validation
        logits_val, _ = forward(Xval, mean, std, Wc, bc, Wf, bf, K)
        pred = logits_val.argmax(axis=1)
        acc = (pred == yval).mean()
        if acc > best_acc:
            best_acc = acc
            best_params = [p.copy() for p in params]
    return best_params, best_acc

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]
    n = len(X)
    n_val = n // 5
    n_tr = n - n_val
    # split: first n_tr train, last n_val validation (tuning split)
    Xtr, ytr = X[:n_tr], y[:n_tr]
    Xval, yval = X[n_tr:], y[n_tr:]
    # compute mean/std on training portion only
    global mean, std
    mean = Xtr.mean(axis=0).astype(np.float32)
    std = Xtr.std(axis=0).astype(np.float32)
    # normalize validation
    Xval_n = zscore(Xval.astype(np.float32), mean, std)
    # try K candidates
    best_K = 16
    best_acc = 0
    best_params = None
    for K in K_CANDIDATES:
        params, acc = train_model(Xtr, ytr, Xval, yval, K, SEED)
        if acc > best_acc:
            best_acc = acc
            best_K = K
            best_params = params
    # retrain on full data with best_K
    mean_full = X.mean(axis=0).astype(np.float32)
    std_full = X.std(axis=0).astype(np.float32)
    # we need to retrain on full X,y
    # reuse train_model but with full data and no validation (just run epochs)
    # We'll do a simplified retrain on full data
    rng = np.random.default_rng(SEED)
    K = best_K
    Wc = (rng.uniform(-1, 1, (K, 3)) * math.sqrt(6.0 / 3)).astype(np.float32)
    bc = np.zeros(K, np.float32)
    Wf = (rng.uniform(-1, 1, (C, 2*K)) * math.sqrt(6.0 / (2*K))).astype(np.float32)
    bf = np.zeros(C, np.float32)
    params = [Wc, bc, Wf, bf]
    ms = [np.zeros_like(p) for p in params]
    vs = [np.zeros_like(p) for p in params]
    t = 0
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            B = len(yb)
            logits, cache = forward(xb, mean_full, std_full, Wc, bc, Wf, bf, K)
            logits -= logits.max(axis=1, keepdims=True)
            exp = np.exp(logits)
            probs = exp / exp.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            dlogits = probs / B
            dWc, dbc = backward(dlogits, cache, Wf, K, B, L2)
            _, _, _, pool = cache
            dWf = dlogits.T @ pool + L2 * Wf
            dbf = dlogits.sum(axis=0)
            grads = [dWc, dbc, dWf, dbf]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                ms[i] = 0.9 * ms[i] + 0.1 * gr
                vs[i] = 0.999 * vs[i] + 0.001 * gr * gr
                m_hat = ms[i] / (1 - 0.9**t)
                v_hat = vs[i] / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    Wc, bc, Wf, bf = params
    # write weights
    magic = 0x434F4E56  # 'CONV'
    header = struct.pack("<6i", magic, d, K, C, 3, 1)
    out = header
    out += mean_full.astype("<f4").tobytes()
    out += std_full.astype("<f4").tobytes()
    out += Wc.astype("<f4").tobytes()
    out += bc.astype("<f4").tobytes()
    out += Wf.astype("<f4").tobytes()
    out += bf.astype("<f4").tobytes()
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3], kernel = hd[4], padding = hd[5];
    if (d != 64 || kernel != 3 || padding != 1 || C != 2 || K <= 0) { fprintf(stderr, "bad weights config\n"); return 3; }
    long expected = 24 + (long)(d * 2 + K * 3 + K + C * 2 * K + C) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *ptr = (const float *)(hd + 6);
    const float *mean = ptr; ptr += d;
    const float *std  = ptr; ptr += d;
    const float *Wc   = ptr; ptr += K * 3;
    const float *bc   = ptr; ptr += K;
    const float *Wf   = ptr; ptr += C * 2 * K;
    const float *bf   = ptr;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(d * sizeof(float));
    float *conv_out = malloc(d * K * sizeof(float));
    float *max_pool = malloc(K * sizeof(float));
    float *avg_pool = malloc(K * sizeof(float));
    float *pool = malloc(2 * K * sizeof(float));
    float *scores = malloc(C * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) norm[j] = (xi[j] - mean[j]) / (std[j] + 1e-8f);
        // conv1d same padding
        for (int j = 0; j < d; j++) {
            for (int f = 0; f < K; f++) {
                float acc = bc[f];
                for (int o = -1; o <= 1; o++) {
                    int idx = j + o;
                    if (idx >= 0 && idx < d) {
                        acc += norm[idx] * Wc[f * 3 + (o + 1)];
                    }
                }
                conv_out[j * K + f] = acc > 0.0f ? acc : 0.0f;
            }
        }
        // pooling
        for (int f = 0; f < K; f++) {
            float mx = -1e30f, sum = 0.0f;
            for (int j = 0; j < d; j++) {
                float v = conv_out[j * K + f];
                if (v > mx) mx = v;
                sum += v;
            }
            max_pool[f] = mx;
            avg_pool[f] = sum / d;
        }
        // concat
        for (int f = 0; f < K; f++) {
            pool[f] = max_pool[f];
            pool[K + f] = avg_pool[f];
        }
        // linear
        for (int c = 0; c < C; c++) {
            float acc = bf[c];
            for (int m = 0; m < 2 * K; m++) acc += pool[m] * Wf[c * (2 * K) + m];
            scores[c] = acc;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```