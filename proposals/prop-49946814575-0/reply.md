```hypothesis
Family: label-conv1d – a tiny 1D CNN (4 filters, kernel=3) with global average pooling and a linear head.
Why: Anomalies (spike, level shift, frequency change) are local temporal patterns; a 1D conv layer captures these better than per-byte linear models while staying extremely small (124 B weights) and fast (≈1k FLOPs/item).
Failure signal: dev accuracy ≤ label-linear baseline.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 50
PATIENCE = 5

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    assert d == 64

    rng = np.random.default_rng(SEED)
    Xf = (X.astype(np.float32) - 127.5) / 127.5

    # split: last 20% for tuning
    n = len(Xf)
    val_n = n // 5
    train_n = n - val_n
    Xtr, Xval = Xf[:train_n], Xf[train_n:]
    ytr, yval = y[:train_n], y[train_n:]

    # architecture
    K, OC = 3, 4
    # He init
    conv_w = (rng.normal(0, math.sqrt(2.0 / K), (OC, K)).astype(np.float32))
    conv_b = np.zeros(OC, np.float32)
    lin_w = (rng.normal(0, math.sqrt(2.0 / OC), (OC, C)).astype(np.float32))
    lin_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(x, training=True):
        # x: (B, 64)
        B = x.shape[0]
        # im2col
        patches = np.lib.stride_tricks.sliding_window_view(x, K, axis=1)  # (B, 62, 3)
        conv_out = patches @ conv_w.T + conv_b  # (B, 62, OC)
        relu_out = np.maximum(conv_out, 0)
        pool = relu_out.mean(axis=1)  # (B, OC)
        logits = pool @ lin_w + lin_b  # (B, C)
        return conv_out, relu_out, pool, logits

    def loss_grad(logits, y):
        B = logits.shape[0]
        max_log = logits.max(axis=1, keepdims=True)
        exp = np.exp(logits - max_log)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), y] -= 1.0
        return probs / B

    def accuracy(logits, y):
        return (logits.argmax(axis=1) == y).mean()

    best_val_acc = -1.0
    best_params = None
    best_epoch = 0
    wait = 0

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(train_n)
        for s in range(0, train_n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = Xtr[idx], ytr[idx]

            conv_out, relu_out, pool, logits = forward(xb)
            g_logits = loss_grad(logits, yb)

            # linear grads
            g_lin_w = pool.T @ g_logits + L2 * lin_w
            g_lin_b = g_logits.sum(axis=0)
            g_pool = g_logits @ lin_w.T

            # pool grad
            g_relu = g_pool[:, None, :] / 62.0  # (B, 1, OC)

            # ReLU grad
            g_conv = g_relu * (conv_out > 0)

            # conv grads
            patches = np.lib.stride_tricks.sliding_window_view(xb, K, axis=1)  # (B, 62, 3)
            g_conv_w = np.einsum('bij,bik->jk', g_conv, patches) + L2 * conv_w
            g_conv_b = g_conv.sum(axis=(0, 1))

            grads = [g_conv_w, g_conv_b, g_lin_w, g_lin_b]
            t = epoch * (train_n // BATCH) + s // BATCH + 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # validation
        _, _, _, val_logits = forward(Xval, training=False)
        val_acc = accuracy(val_logits, yval)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]
            best_epoch = epoch
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break

    # retrain on all data for best_epoch+1 epochs
    conv_w, conv_b, lin_w, lin_b = best_params
    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    for epoch in range(best_epoch + 1):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = Xf[idx], y[idx]

            conv_out, relu_out, pool, logits = forward(xb)
            g_logits = loss_grad(logits, yb)

            g_lin_w = pool.T @ g_logits + L2 * lin_w
            g_lin_b = g_logits.sum(axis=0)
            g_pool = g_logits @ lin_w.T

            g_relu = g_pool[:, None, :] / 62.0
            g_conv = g_relu * (conv_out > 0)

            patches = np.lib.stride_tricks.sliding_window_view(xb, K, axis=1)
            g_conv_w = np.einsum('bij,bik->jk', g_conv, patches) + L2 * conv_w
            g_conv_b = g_conv.sum(axis=(0, 1))

            grads = [g_conv_w, g_conv_b, g_lin_w, g_lin_b]
            t = epoch * (n // BATCH) + s // BATCH + 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # save weights
    magic = 0x434F4E56  # 'CONV'
    out = struct.pack("<5i", magic, d, C, OC, K)
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += lin_w.astype("<f4").tobytes()
    out += lin_b.astype("<f4").tobytes()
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434F4E56) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], C = hd[2], OC = hd[3], K = hd[4];
    if (d != 64 || C != 2 || OC != 4 || K != 3) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20 + (long)OC * K * 4 + OC * 4 + (long)OC * C * 4 + C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *conv_w = p; p += OC * K;
    const float *conv_b = p; p += OC;
    const float *lin_w = p; p += OC * C;
    const float *lin_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float in_f[64];
    float pool[4];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) in_f[j] = (xi[j] - 127.5f) / 127.5f;

        for (int f = 0; f < OC; f++) pool[f] = 0.0f;
        for (int t = 0; t <= d - K; t++) {
            for (int f = 0; f < OC; f++) {
                float acc = conv_b[f];
                for (int kk = 0; kk < K; kk++) acc += in_f[t + kk] * conv_w[f * K + kk];
                if (acc > 0.0f) pool[f] += acc;
            }
        }
        for (int f = 0; f < OC; f++) pool[f] /= (d - K + 1);

        for (int c = 0; c < C; c++) {
            logits[c] = lin_b[c];
            for (int f = 0; f < OC; f++) logits[c] += pool[f] * lin_w[f * C + c];
        }
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```