```hypothesis
Family: label-conv1d. A tiny 1D CNN (8 filters, kernel 5, ReLU, global average pooling, linear) captures temporal patterns (spikes, shifts, frequency changes) that per-byte linear models miss. Training uses Adam on normalized bytes with validation split for epoch selection. If dev accuracy does not exceed label-linear by >1% or inference cost exceeds 2x, the family fails.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
CONV_C = 8
KERNEL = 5
SAMPLES = 600000

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def init_weights(rng, d, C):
    scale = math.sqrt(2.0 / KERNEL)
    conv_W = (rng.normal(0, scale, (CONV_C, KERNEL))).astype(np.float32)
    conv_b = np.zeros(CONV_C, np.float32)
    scale2 = math.sqrt(2.0 / CONV_C)
    fc_W = (rng.normal(0, scale2, (CONV_C, C))).astype(np.float32)
    fc_b = np.zeros(C, np.float32)
    return [conv_W, conv_b, fc_W, fc_b]

def forward(params, X):
    conv_W, conv_b, fc_W, fc_b = params
    B = X.shape[0]
    windows = np.lib.stride_tricks.sliding_window_view(X, window_shape=KERNEL, axis=1)
    conv_out = windows @ conv_W.T + conv_b
    relu = np.maximum(conv_out, 0)
    pool = relu.mean(axis=1)
    logits = pool @ fc_W + fc_b
    return logits, pool, relu, windows

def loss_and_grad(params, X, y):
    B = X.shape[0]
    logits, pool, relu, windows = forward(params, X)
    max_log = logits.max(axis=1, keepdims=True)
    exp_log = np.exp(logits - max_log)
    probs = exp_log / exp_log.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    dlogits = probs / B
    dfc_W = pool.T @ dlogits
    dfc_b = dlogits.sum(axis=0)
    dpool = dlogits @ fc_W.T
    T_out = relu.shape[1]
    drelu = dpool[:, np.newaxis, :] / T_out
    drelu = np.broadcast_to(drelu, relu.shape).copy()
    drelu[relu == 0] = 0
    dconv_W = drelu.transpose(0,2,1) @ windows
    dconv_W = dconv_W.sum(axis=0)
    dconv_b = drelu.sum(axis=(0,1))
    dconv_W += L2 * params[0]
    dfc_W += L2 * params[2]
    return [dconv_W, dconv_b, dfc_W, dfc_b]

def accuracy(params, X, y):
    logits, _, _, _ = forward(params, X)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def train_one_epoch(params, state, X, y, rng):
    n = X.shape[0]
    order = rng.permutation(n)
    t = state[-1]
    for s in range(0, n, BATCH):
        idx = order[s:s+BATCH]
        xb, yb = X[idx], y[idx]
        grads = loss_and_grad(params, xb, yb)
        t += 1
        for i, (p, gr) in enumerate(zip(params, grads)):
            m, v = state[i]
            m *= 0.9; m += 0.1 * gr
            v *= 0.999; v += 0.001 * gr * gr
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    state[4] = t
    return params

def copy_params(params):
    return [p.copy() for p in params]

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    X = (X.astype(np.float32) - 127.5) / 127.5
    n = X.shape[0]
    tune_size = n // 5
    train_X, train_y = X[:-tune_size], y[:-tune_size]
    tune_X, tune_y = X[-tune_size:], y[-tune_size:]
    
    rng = np.random.default_rng(SEED)
    params = init_weights(rng, d, C)
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params] + [0]
    
    best_epoch = 0
    best_acc = -1.0
    best_params = None
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / train_X.shape[0]))
    
    for epoch in range(1, max_epochs + 1):
        params = train_one_epoch(params, state, train_X, train_y, rng)
        acc = accuracy(params, tune_X, tune_y)
        if acc > best_acc:
            best_acc = acc
            best_epoch = epoch
            best_params = copy_params(params)
    
    rng2 = np.random.default_rng(SEED)
    params = init_weights(rng2, d, C)
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params] + [0]
    for epoch in range(best_epoch):
        params = train_one_epoch(params, state, X, y, rng2)
    
    conv_W, conv_b, fc_W, fc_b = params
    magic = 0x564E4F53  # 'CONV' little-endian
    header = struct.pack("<5i", magic, d, C, CONV_C, KERNEL)
    data = (conv_W.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            fc_W.astype("<f4").tobytes() +
            fc_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + data)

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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x564E4F53) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], C = hd[2], CONV_C = hd[3], KERNEL = hd[4];
    if (d != 64 || C != 2 || CONV_C != 8 || KERNEL != 5) {
        fprintf(stderr, "unexpected architecture: d=%d C=%d CONV_C=%d KERNEL=%d\n", d, C, CONV_C, KERNEL);
        return 3;
    }
    int T_out = d - KERNEL + 1;
    size_t expected = 20 + 4L * (CONV_C * KERNEL + CONV_C + CONV_C * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld vs %zu\n", nw, expected); return 3; }
    float *p = (float *)(wb + 20);
    float *conv_W = p; p += CONV_C * KERNEL;
    float *conv_b = p; p += CONV_C;
    float *fc_W = p; p += CONV_C * C;
    float *fc_b = p;
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *pool_sum = malloc(sizeof(float) * CONV_C);
    float *logits = malloc(sizeof(float) * C);
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < CONV_C; c++) pool_sum[c] = 0.0f;
        for (int t = 0; t < T_out; t++) {
            for (int c = 0; c < CONV_C; c++) {
                float sum = conv_b[c];
                for (int kk = 0; kk < KERNEL; kk++) {
                    float val = (xi[t + kk] - 127.5f) / 127.5f;
                    sum += val * conv_W[c * KERNEL + kk];
                }
                float relu = sum > 0.0f ? sum : 0.0f;
                pool_sum[c] += relu;
            }
        }
        for (int c = 0; c < CONV_C; c++) pool_sum[c] /= T_out;
        for (int cl = 0; cl < C; cl++) {
            float sum = fc_b[cl];
            for (int c = 0; c < CONV_C; c++) {
                sum += pool_sum[c] * fc_W[c * C + cl];
            }
            logits[cl] = sum;
        }
        unsigned char best = 0;
        for (int cl = 1; cl < C; cl++) if (logits[cl] > logits[best]) best = (unsigned char)cl;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```