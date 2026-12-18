```hypothesis
A tiny 1D CNN with per-position normalization captures local temporal anomalies (spikes, level shifts, frequency changes) better than a linear model. With 8 filters of kernel 3, global average pooling, and a linear head, it has ~180 parameters – far fewer than an MLP – and runs in microseconds. If dev accuracy does not beat label-linear by ≥1%, the inductive bias is insufficient.
```

```python
"""1D CNN family for anomaly detection on 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, numpy only.
Architecture: per-position z-score -> Conv1D(8 filters, kernel=3, ReLU) -> GlobalAvgPool -> Linear(2).
Exports: magic 0x414E4F4D, d, nf, ks, C; float32 mean[d], std[d], conv_w[nf][ks], conv_b[nf], lin_w[nf][C], lin_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
EPOCHS = 50
BATCH = 64
NF = 8          # number of filters
KS = 3          # kernel size
C = 2           # classes

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # per-position normalization
    Xf = X.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std   # (n, d)

    # weights
    conv_w = (rng.normal(0, math.sqrt(2.0 / (KS * 1)), (NF, KS)).astype(np.float32))  # He init
    conv_b = np.zeros(NF, np.float32)
    lin_w = (rng.normal(0, math.sqrt(2.0 / NF), (NF, C)).astype(np.float32))
    lin_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    def forward_batch(xb):
        # xb: (b, d)
        b = xb.shape[0]
        # conv1d: (b, d) -> (b, nf, d-ks+1)
        out_len = d - KS + 1
        conv_out = np.zeros((b, NF, out_len), np.float32)
        for f in range(NF):
            for k in range(KS):
                conv_out[:, f, :] += xb[:, k:k+out_len] * conv_w[f, k]
        conv_out += conv_b.reshape(1, NF, 1)
        relu_out = np.maximum(conv_out, 0)
        # global average pooling
        gap = relu_out.mean(axis=2)   # (b, nf)
        # linear
        logits = gap @ lin_w + lin_b  # (b, C)
        return logits, gap, relu_out, conv_out

    def loss_grad(logits, yb):
        # softmax cross-entropy
        b = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(b), yb] -= 1.0
        grad_logits = probs / b
        return grad_logits.astype(np.float32)

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = Xn[idx], y[idx]
            logits, gap, relu_out, conv_out = forward_batch(xb)
            g_logits = loss_grad(logits, yb)   # (b, C)

            # linear grad
            g_lin_w = gap.T @ g_logits
            g_lin_b = g_logits.sum(axis=0)
            g_gap = g_logits @ lin_w.T   # (b, nf)

            # relu grad
            g_relu = g_gap[:, :, None] / (d - KS + 1)   # (b, nf, 1) broadcast to (b, nf, out_len)
            g_relu = g_relu * (relu_out > 0)

            # conv grad
            g_conv_w = np.zeros_like(conv_w)
            g_conv_b = np.zeros_like(conv_b)
            for f in range(NF):
                g_conv_b[f] = g_relu[:, f, :].sum()
                for k in range(KS):
                    g_conv_w[f, k] = (xb[:, k:k+out_len] * g_relu[:, f, :]).sum()

            grads = [g_conv_w, g_conv_b, g_lin_w, g_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # pack weights
    magic = 0x414E4F4D  # 'ANOM'
    header = struct.pack("<5i", magic, d, NF, KS, C)
    payload = b""
    payload += mean.astype("<f4").tobytes()
    payload += std.astype("<f4").tobytes()
    payload += conv_w.astype("<f4").tobytes()
    payload += conv_b.astype("<f4").tobytes()
    payload += lin_w.astype("<f4").tobytes()
    payload += lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + payload)

if __name__ == "__main__":
    main()
```

```c
/* 1D CNN inference for anomaly detection: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: 1 byte class (0 or 1).
 * Weights format: magic 0x414E4F4D, int32 d, nf, ks, C; float32 mean[d], std[d],
 * conv_w[nf][ks], conv_b[nf], lin_w[nf][C], lin_b[C]. */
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
    if (N == 0) return 0;  // start-up only

    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], nf = hd[2], ks = hd[3], C = hd[4];
    if (d != 64 || nf != 8 || ks != 3 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20 + 4L * (d + d + nf * ks + nf + nf * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + nf * ks;
    const float *lin_w = conv_b + nf;
    const float *lin_b = lin_w + nf * C;

    unsigned char *x = slurp(argv[2], &nx);
    float *xn = malloc(d * sizeof(float));
    float *conv_out = malloc(nf * (d - ks + 1) * sizeof(float));
    float *gap = malloc(nf * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mean[j]) / std[j];

        // conv1d + ReLU
        int out_len = d - ks + 1;
        for (int f = 0; f < nf; f++) {
            for (int t = 0; t < out_len; t++) {
                float acc = conv_b[f];
                for (int kk = 0; kk < ks; kk++) {
                    acc += xn[t + kk] * conv_w[f * ks + kk];
                }
                conv_out[f * out_len + t] = acc > 0 ? acc : 0;
            }
        }

        // global average pooling
        for (int f = 0; f < nf; f++) {
            float sum = 0;
            for (int t = 0; t < out_len; t++) sum += conv_out[f * out_len + t];
            gap[f] = sum / out_len;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float acc = lin_b[c];
            for (int f = 0; f < nf; f++) acc += gap[f] * lin_w[f * C + c];
            logits[c] = acc;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(xn); free(conv_out); free(gap); free(logits); free(x);
    return 0;
}
```