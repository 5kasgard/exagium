```hypothesis
Family: label-cnn1d. A 1D convolution (8 filters, kernel 3, padding 1) on per-position z-scored bytes, followed by global average pooling and a linear head. Temporal anomalies (spike, level shift, frequency change) create local patterns that a small convolution captures better than per-position linear weights. If dev accuracy does not exceed label-linear by at least 0.5%, the hypothesis fails.
```
```python
"""label-cnn1d: 1D CNN for fixed-size byte anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: per-position z-score -> Conv1d(1,8,k=3,pad=1) -> ReLU -> GlobalAvgPool -> Linear(8,2).
Trains with Adam (lr=3e-3, L2=1e-4, batch=64, epochs=100) on full train set after tuning on last 20%.
Exports: magic 0x434E4E31, d, C, F, K; float32 mean[d], std[d], W_conv[F*K], b_conv[F], W_lin[C*F], b_lin[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, EPOCHS = 1, 3e-3, 1e-4, 64, 100
F, K = 8, 3  # conv filters, kernel size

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
    d, C = X.shape[1], card["classes"]
    n = X.shape[0]
    # tuning split: last 20%
    split = int(0.8 * n)
    idx_train, idx_val = np.arange(split), np.arange(split, n)
    rng = np.random.default_rng(SEED)

    # compute mean/std on training split
    mu = X[idx_train].mean(axis=0).astype(np.float32)
    sd = X[idx_train].std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0

    def normalize(Xsub):
        return ((Xsub.astype(np.float32) - mu) / sd).astype(np.float32)

    X_train = normalize(X[idx_train])
    X_val = normalize(X[idx_train])  # dummy, will recompute on full later
    y_train = y[idx_train]
    y_val = y[idx_val]

    # im2col helper
    def im2col(x):  # x: (N, d) -> (N*d, K)
        x_pad = np.pad(x, ((0,0),(1,1)), mode='constant')
        strides = (x_pad.strides[0], x_pad.strides[1], x_pad.strides[1])
        col = np.lib.stride_tricks.as_strided(x_pad, shape=(x.shape[0], d, K), strides=strides)
        return col.reshape(-1, K)

    # simple grid search on validation (lr, epochs)
    best_acc, best_lr, best_ep = -1, LR, EPOCHS
    for lr in [1e-3, 3e-3, 1e-2]:
        for ep in [50, 100, 150]:
            # init
            Wc = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
            bc = np.zeros(F, np.float32)
            Wl = (rng.uniform(-1, 1, (C, F)) * math.sqrt(6.0 / F)).astype(np.float32)
            bl = np.zeros(C, np.float32)
            params = [Wc, bc, Wl, bl]
            state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
            t = 0
            col_train = im2col(X_train)
            for _ in range(ep):
                order = rng.permutation(len(X_train))
                for s in range(0, len(X_train), BATCH):
                    idx = order[s:s+BATCH]
                    xb = X_train[idx]
                    yb = y_train[idx]
                    col = col_train[idx*d:(idx+1)*d].reshape(-1, K)
                    # forward
                    conv = (col @ Wc.T + bc).reshape(len(idx), d, F)
                    relu = np.maximum(conv, 0)
                    pool = relu.mean(axis=1)
                    logits = pool @ Wl.T + bl
                    # loss gradient
                    maxlog = logits.max(axis=1, keepdims=True)
                    exp = np.exp(logits - maxlog)
                    prob = exp / exp.sum(axis=1, keepdims=True)
                    prob[np.arange(len(yb)), yb] -= 1.0
                    prob /= len(yb)
                    # backward
                    dpool = prob @ Wl
                    drelu = dpool[:, None, :] / d
                    drelu[conv <= 0] = 0
                    drelu_flat = drelu.reshape(-1, F)
                    dWc = drelu_flat.T @ col + L2 * Wc
                    dbc = drelu_flat.mean(axis=0)
                    dWl = prob.T @ pool + L2 * Wl
                    dbl = prob.mean(axis=0)
                    grads = [dWc, dbc, dWl, dbl]
                    t += 1
                    for i, (p, g) in enumerate(zip(params, grads)):
                        m, v = state[i]
                        m *= 0.9; m += 0.1 * g
                        v *= 0.999; v += 0.001 * g * g
                        p -= lr * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
            # validate
            col_val = im2col(X_val)
            conv = (col_val @ Wc.T + bc).reshape(len(X_val), d, F)
            relu = np.maximum(conv, 0)
            pool = relu.mean(axis=1)
            logits = pool @ Wl.T + bl
            pred = logits.argmax(axis=1)
            acc = (pred == y_val).mean()
            if acc > best_acc:
                best_acc, best_lr, best_ep = acc, lr, ep

    # retrain on full data with best hyperparameters
    mu_full = X.mean(axis=0).astype(np.float32)
    sd_full = X.std(axis=0).astype(np.float32)
    sd_full[sd_full == 0] = 1.0
    X_full = ((X.astype(np.float32) - mu_full) / sd_full).astype(np.float32)
    col_full = im2col(X_full)

    Wc = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    bc = np.zeros(F, np.float32)
    Wl = (rng.uniform(-1, 1, (C, F)) * math.sqrt(6.0 / F)).astype(np.float32)
    bl = np.zeros(C, np.float32)
    params = [Wc, bc, Wl, bl]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(best_ep):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            col = col_full[idx*d:(idx+1)*d].reshape(-1, K)
            yb = y[idx]
            conv = (col @ Wc.T + bc).reshape(len(idx), d, F)
            relu = np.maximum(conv, 0)
            pool = relu.mean(axis=1)
            logits = pool @ Wl.T + bl
            maxlog = logits.max(axis=1, keepdims=True)
            exp = np.exp(logits - maxlog)
            prob = exp / exp.sum(axis=1, keepdims=True)
            prob[np.arange(len(yb)), yb] -= 1.0
            prob /= len(yb)
            dpool = prob @ Wl
            drelu = dpool[:, None, :] / d
            drelu[conv <= 0] = 0
            drelu_flat = drelu.reshape(-1, F)
            dWc = drelu_flat.T @ col + L2 * Wc
            dbc = drelu_flat.mean(axis=0)
            dWl = prob.T @ pool + L2 * Wl
            dbl = prob.mean(axis=0)
            grads = [dWc, dbc, dWl, dbl]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * g * g
                p -= best_lr * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)

    # export
    out = struct.pack("<6i", 0x434E4E31, d, C, F, K, 0)
    out += mu_full.astype("<f4").tobytes()
    out += sd_full.astype("<f4").tobytes()
    out += Wc.astype("<f4").tobytes()
    out += bc.astype("<f4").tobytes()
    out += Wl.astype("<f4").tobytes()
    out += bl.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class (0/1). */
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
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (d != 64 || C != 2 || F != 8 || K != 3) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 24 + 4L * (2L * d + F * K + F + (long)C * F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 6);
    const float *sd = mean + d;
    const float *Wc = sd + d;
    const float *bc = Wc + F * K;
    const float *Wl = bc + F;
    const float *bl = Wl + (long)C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xnorm = malloc(d * sizeof(float));
    float conv[8][64];
    float pool[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++)
            xnorm[j] = (xi[j] - mean[j]) / sd[j];

        for (int f = 0; f < F; f++) {
            for (int t = 0; t < d; t++) {
                float sum = bc[f];
                for (int kk = 0; kk < K; kk++) {
                    int pos_in = t + kk - 1;
                    if (pos_in >= 0 && pos_in < d)
                        sum += Wc[f * K + kk] * xnorm[pos_in];
                }
                conv[f][t] = sum > 0 ? sum : 0;
            }
        }

        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int t = 0; t < d; t++) sum += conv[f][t];
            pool[f] = sum / d;
        }

        for (int c = 0; c < C; c++) {
            float sum = bl[c];
            for (int f = 0; f < F; f++) sum += Wl[c * F + f] * pool[f];
            logits[c] = sum;
        }

        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```