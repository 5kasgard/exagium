```hypothesis
Family: label-tconv (tiny 1D convolution + global max pooling + linear).
Why: Anomalies (spikes, level shifts, frequency changes) create localized, translation-invariant signatures in the 64-sample windows; a few small kernels can detect them, max pooling aggregates without extra parameters, and the whole model stays tiny.
Failure: dev accuracy ≤ 0.9705 (featlog) or instructions/item > 10000.
```

```python
"""label-tconv: tiny 1D convolution (8 filters, kernel 3) + global max pool + linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format (little-endian):
  magic(0x54434E31), d, nf, ks, C,
  mean[d], std[d],
  conv_w[nf][ks], conv_b[nf],
  lin_w[nf][C], lin_b[C]  (all float32)"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, EPOCHS = 1e-2, 1e-4, 64, 50
NF, KS = 8, 3          # 8 filters, kernel size 3
VAL_SPLIT = 0.2        # last 20% for tuning (per card)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 64
    C = card["classes"]                 # 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # split for validation (last 20%)
    val_n = int(n * VAL_SPLIT)
    tr_n = n - val_n
    X_tr, y_tr = X[:tr_n], y[:tr_n]
    X_val, y_val = X[tr_n:], y[tr_n:]

    # per-position z-score statistics on training set
    mu = X_tr.mean(axis=0).astype(np.float32)
    sd = X_tr.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0

    def preprocess(X_raw):
        return ((X_raw.astype(np.float32) - mu) / sd).astype(np.float32)  # (n, d)

    Z_tr = preprocess(X_tr)
    Z_val = preprocess(X_val)

    # model parameters
    rng = np.random.default_rng(SEED)
    # conv: (nf, ks)
    conv_w = rng.normal(0, math.sqrt(2.0 / (ks * 1)), (NF, KS)).astype(np.float32)
    conv_b = np.zeros(NF, np.float32)
    # linear: (nf, C)
    lin_w = rng.normal(0, math.sqrt(2.0 / NF), (NF, C)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    def forward(Z):
        # Z: (n, d)
        n = Z.shape[0]
        # conv1d: (n, d-ks+1, nf)
        out_len = d - KS + 1
        conv_out = np.zeros((n, out_len, NF), np.float32)
        for f in range(NF):
            for k in range(KS):
                conv_out[:, :, f] += Z[:, k:k+out_len] * conv_w[f, k]
            conv_out[:, :, f] += conv_b[f]
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # global max pool over time -> (n, NF)
        pooled = conv_out.max(axis=1)
        # linear
        logits = pooled @ lin_w + lin_b
        return logits, pooled, conv_out

    def loss_grad(logits, y):
        # softmax cross-entropy gradient
        n = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(n), y] -= 1.0
        return probs / n  # (n, C)

    best_val_acc = -1.0
    best_params = None

    for epoch in range(EPOCHS):
        order = rng.permutation(tr_n)
        for s in range(0, tr_n, BATCH):
            idx = order[s:s+BATCH]
            z, yy = Z_tr[idx], y_tr[idx]
            logits, pooled, conv_out = forward(z)
            g_logits = loss_grad(logits, yy)                 # (B, C)
            # linear grads
            g_lin_w = pooled.T @ g_logits + L2 * lin_w       # (NF, C)
            g_lin_b = g_logits.sum(axis=0)                   # (C,)
            # backprop to pooled
            g_pooled = g_logits @ lin_w.T                    # (B, NF)
            # backprop through max pool: route gradient to max positions
            g_conv_out = np.zeros_like(conv_out)             # (B, out_len, NF)
            for f in range(NF):
                max_idx = conv_out[:, :, f].argmax(axis=1)   # (B,)
                g_conv_out[np.arange(len(idx)), max_idx, f] = g_pooled[:, f]
            # ReLU mask
            g_conv_out[conv_out == 0] = 0
            # conv grads
            g_conv_w = np.zeros_like(conv_w)
            g_conv_b = np.zeros_like(conv_b)
            for f in range(NF):
                for k in range(KS):
                    g_conv_w[f, k] = np.sum(z[:, k:k+out_len] * g_conv_out[:, :, f]) + L2 * conv_w[f, k]
                g_conv_b[f] = g_conv_out[:, :, f].sum()
            grads = [g_conv_w, g_conv_b, g_lin_w, g_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

        # validation accuracy
        val_logits, _, _ = forward(Z_val)
        val_pred = val_logits.argmax(axis=1)
        val_acc = (val_pred == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]

    # retrain on full data with best params (or just use best_params)
    conv_w, conv_b, lin_w, lin_b = best_params

    # write weights.bin
    magic = 0x54434E31  # 'TCN1'
    header = struct.pack("<5i", magic, d, NF, KS, C)
    body = (mu.tobytes() + sd.tobytes() +
            conv_w.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes() +
            lin_w.astype("<f4").tobytes() + lin_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-tconv inference: ./infer weights.bin in.rec N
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
    if (hd[0] != 0x54434E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], NF = hd[2], KS = hd[3], C = hd[4];
    if (d != 64 || NF != 8 || KS != 3 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 20 + (size_t)d * 2 * 4 + (size_t)NF * KS * 4 + (size_t)NF * 4 +
                      (size_t)NF * C * 4 + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *sd   = mean + d;
    const float *conv_w = sd + d;
    const float *conv_b = conv_w + NF * KS;
    const float *lin_w  = conv_b + NF;
    const float *lin_b  = lin_w + NF * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(d * sizeof(float));
    float *conv_out = malloc((d - KS + 1) * NF * sizeof(float));
    float *pooled = malloc(NF * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) z[j] = (xi[j] - mean[j]) / sd[j];
        // conv1d + ReLU
        int out_len = d - KS + 1;
        for (int f = 0; f < NF; f++) {
            float maxv = -INFINITY;
            for (int t = 0; t < out_len; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < KS; kk++) sum += z[t + kk] * conv_w[f * KS + kk];
                if (sum < 0) sum = 0;
                conv_out[t * NF + f] = sum;
                if (sum > maxv) maxv = sum;
            }
            pooled[f] = maxv;
        }
        // linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < NF; f++) sum += pooled[f] * lin_w[f * C + c];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```