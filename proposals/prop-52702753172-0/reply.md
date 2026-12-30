```hypothesis
A tiny 1D CNN (8 filters, kernel=5) with global average pooling and a linear head captures local
anomaly patterns (spike, step, frequency change) better than a linear model. The model has ~66
parameters, so it trains fast and infers in ~3k instructions/item. If dev accuracy ≤0.986 or cost
>10k, the family does not improve the frontier.
```

```python
"""label-conv1d: 1D conv (8 filters, kernel=5) + ReLU + global avg pool + linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Weights format (little-endian):
  uint32 magic=0x434E5631  ('1VNC')
  uint32 d=64, nf=8, ks=5, C=2
  float32 mean[64], std[64]
  float32 conv_w[nf][ks], conv_b[nf]
  float32 lin_w[C][nf], lin_b[C]
"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1e-3, 1e-4, 64, 600000, 100
NF, KS = 8, 5          # 8 filters, kernel size 5
VAL_FRAC = 0.2         # last 20% for validation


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
    d = X.shape[1]
    C = card["classes"]
    assert d == 64 and C == 2 and NF == 8 and KS == 5

    rng = np.random.default_rng(SEED)

    # per-position z-score
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = (X.astype(np.float32) - mu) / sd           # (N, 64)

    # validation split (last 20%)
    n = Xn.shape[0]
    n_val = int(n * VAL_FRAC)
    idx = np.arange(n)
    rng.shuffle(idx)
    tr_idx, val_idx = idx[n_val:], idx[:n_val]
    Xtr, ytr = Xn[tr_idx], y[tr_idx]
    Xval, yval = Xn[val_idx], y[val_idx]

    # parameters
    conv_w = (rng.uniform(-1, 1, (NF, KS)) * math.sqrt(6.0 / KS)).astype(np.float32)
    conv_b = np.zeros(NF, np.float32)
    lin_w  = (rng.uniform(-1, 1, (C, NF)) * math.sqrt(6.0 / NF)).astype(np.float32)
    lin_b  = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(x):
        # x: (B, 64)
        B = x.shape[0]
        # conv1d: 8 filters, kernel 5, stride 1, no padding -> (B, 60, 8)
        out_len = d - KS + 1
        conv_out = np.zeros((B, out_len, NF), np.float32)
        for f in range(NF):
            for k in range(KS):
                conv_out[:, :, f] += x[:, k:k+out_len] * conv_w[f, k]
        conv_out += conv_b
        np.maximum(conv_out, 0, out=conv_out)       # ReLU
        # global average pool -> (B, 8)
        pooled = conv_out.mean(axis=1)
        # linear
        logits = pooled @ lin_w.T + lin_b
        return logits, pooled, conv_out

    def softmax_grad(logits, y_true):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_true)), y_true] -= 1.0
        return probs / len(y_true)                  # (B, C)

    best_val_acc = -1.0
    best_params = None
    t = 0

    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / len(Xtr)))):
        order = rng.permutation(len(Xtr))
        for s in range(0, len(Xtr), BATCH):
            idx = order[s:s+BATCH]
            xb, yb = Xtr[idx], ytr[idx]
            logits, pooled, conv_out = forward(xb)
            g = softmax_grad(logits, yb)            # (B, C)

            # grad lin
            grad_lin_w = g.T @ pooled + L2 * lin_w
            grad_lin_b = g.sum(axis=0)

            # grad pooled
            grad_pooled = g @ lin_w                 # (B, NF)

            # grad conv_out (before pool)
            grad_conv_out = grad_pooled[:, None, :] / conv_out.shape[1]   # (B, 60, NF)
            # ReLU mask
            grad_conv_out *= (conv_out > 0)

            # grad conv_w, conv_b
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = grad_conv_out.sum(axis=(0,1))
            for f in range(NF):
                for k in range(KS):
                    grad_conv_w[f, k] = (xb[:, k:k+conv_out.shape[1]] * grad_conv_out[:, :, f]).sum()
            grad_conv_w += L2 * conv_w

            grads = [grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # validation
        val_logits, _, _ = forward(Xval)
        val_pred = val_logits.argmax(axis=1)
        val_acc = (val_pred == yval).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]

    # retrain on full data with best params as initialization? 
    # Simpler: just use best_params and do a few more epochs on full data.
    conv_w, conv_b, lin_w, lin_b = best_params
    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for epoch in range(5):   # few epochs on full data
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = Xn[idx], y[idx]
            logits, pooled, conv_out = forward(xb)
            g = softmax_grad(logits, yb)
            grad_lin_w = g.T @ pooled + L2 * lin_w
            grad_lin_b = g.sum(axis=0)
            grad_pooled = g @ lin_w
            grad_conv_out = grad_pooled[:, None, :] / conv_out.shape[1]
            grad_conv_out *= (conv_out > 0)
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = grad_conv_out.sum(axis=(0,1))
            for f in range(NF):
                for k in range(KS):
                    grad_conv_w[f, k] = (xb[:, k:k+conv_out.shape[1]] * grad_conv_out[:, :, f]).sum()
            grad_conv_w += L2 * conv_w
            grads = [grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights.bin
    magic = 0x434E5631
    header = struct.pack("<5I", magic, d, NF, KS, C)
    body = (mu.tobytes() + sd.tobytes() +
            conv_w.tobytes() + conv_b.tobytes() +
            lin_w.tobytes() + lin_b.tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1). */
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
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], NF = hd[2], KS = hd[3], C = hd[4];
    if (d != 64 || NF != 8 || KS != 5 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 20 + 4*(2*d + NF*KS + NF + C*NF + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *conv_w = sd + d;
    const float *conv_b = conv_w + NF*KS;
    const float *lin_w = conv_b + NF;
    const float *lin_b = lin_w + C*NF;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float xn[64];
    float conv_out[60][8];
    float pooled[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mu[j]) / sd[j];
        int out_len = d - KS + 1;
        for (int t = 0; t < out_len; t++)
            for (int f = 0; f < NF; f++)
                conv_out[t][f] = conv_b[f];
        for (int f = 0; f < NF; f++)
            for (int kk = 0; kk < KS; kk++)
                for (int t = 0; t < out_len; t++)
                    conv_out[t][f] += xn[t+kk] * conv_w[f*KS + kk];
        for (int t = 0; t < out_len; t++)
            for (int f = 0; f < NF; f++)
                if (conv_out[t][f] < 0) conv_out[t][f] = 0;
        for (int f = 0; f < NF; f++) {
            float sum = 0;
            for (int t = 0; t < out_len; t++) sum += conv_out[t][f];
            pooled[f] = sum / out_len;
        }
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < NF; f++) sum += pooled[f] * lin_w[c*NF + f];
            logits[c] = sum;
        }
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```