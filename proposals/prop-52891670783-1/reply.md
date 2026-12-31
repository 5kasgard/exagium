```hypothesis
Family: anomcnn — a tiny 1D CNN with per-position normalization, 8 filters of width 3, ReLU, global max-pooling, and a 2-class linear head. The 64-sample quantized sinusoids contain local anomalies (spikes, level shifts, frequency changes) that are translation-invariant; a small convolutional layer can detect these patterns better than a linear model while adding only ~2k FLOPs/item. If dev accuracy does not beat label-linear by ≥0.5% (≈0.975), the extra complexity is not warranted.
```
```python
"""anomcnn: 1D CNN for anomaly detection on 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, numpy+stdlib only.
Architecture: per-position z-score -> Conv1D(8 filters, kernel=3, pad=1) -> ReLU -> GlobalMaxPool -> Linear(2).
Weights format (little-endian):
  int32 magic=0x414E4F4D, d=64, K=8, F=3, C=2
  float32 mean[d], std[d], conv_w[K*F], conv_b[K], fc_w[K*C], fc_b[C]"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
BATCH = 64
EPOCHS = 50
K = 8          # number of filters
F = 3          # filter size (odd)
PAD = F // 2   # 1
C = 2          # classes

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

    # per-position normalization stats
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0

    # normalize training data
    Xn = (X.astype(np.float32) - mean) / std   # (n, d)

    # initialize parameters
    # conv_w: (K, F)
    conv_w = (rng.uniform(-1, 1, (K, F)) * math.sqrt(6.0 / (F * 1))).astype(np.float32)
    conv_b = np.zeros(K, np.float32)
    # fc_w: (K, C), fc_b: (C)
    fc_w = (rng.uniform(-1, 1, (K, C)) * math.sqrt(6.0 / K)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    def forward(x):
        # x: (B, d)
        B = x.shape[0]
        # conv1d with padding=1
        # pad x with zeros on both sides
        x_pad = np.pad(x, ((0,0),(PAD,PAD)), mode='constant')  # (B, d+2)
        # output length = d
        out = np.zeros((B, d, K), np.float32)
        for k in range(K):
            for fi in range(F):
                out[:, :, k] += x_pad[:, fi:fi+d] * conv_w[k, fi]
            out[:, :, k] += conv_b[k]
        # ReLU
        np.maximum(out, 0, out=out)
        # global max pool over time
        pooled = out.max(axis=1)   # (B, K)
        # linear
        logits = pooled @ fc_w + fc_b   # (B, C)
        return logits, out, pooled

    def softmax_cross_entropy(logits, y):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(len(y)), y] + 1e-12).mean()
        grad = probs.copy()
        grad[np.arange(len(y)), y] -= 1.0
        grad /= len(y)
        return loss, grad

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = Xn[idx]
            yb = y[idx]
            logits, conv_out, pooled = forward(xb)
            loss, grad_logits = softmax_cross_entropy(logits, yb)

            # backward
            # grad_logits: (B, C)
            grad_fc_w = pooled.T @ grad_logits
            grad_fc_b = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ fc_w.T   # (B, K)

            # max pool backward: route gradient to max positions
            grad_conv_out = np.zeros_like(conv_out)
            for b in range(grad_pooled.shape[0]):
                for k in range(K):
                    max_pos = np.argmax(conv_out[b, :, k])
                    grad_conv_out[b, max_pos, k] = grad_pooled[b, k]

            # ReLU backward
            grad_conv_out[conv_out <= 0] = 0

            # conv backward
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            x_pad = np.pad(xb, ((0,0),(PAD,PAD)), mode='constant')
            for k in range(K):
                for fi in range(F):
                    grad_conv_w[k, fi] = np.sum(x_pad[:, fi:fi+d] * grad_conv_out[:, :, k])
                grad_conv_b[k] = grad_conv_out[:, :, k].sum()

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

            conv_w, conv_b, fc_w, fc_b = params

    # pack weights
    magic = 0x414E4F4D  # 'ANOM'
    header = struct.pack("<5i", magic, d, K, F, C)
    body = (mean.tobytes() + std.tobytes() +
            conv_w.tobytes() + conv_b.tobytes() +
            fc_w.tobytes() + fc_b.tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* anomcnn inference: ./infer weights.bin in.rec N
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 20 || hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (d != 64 || K != 8 || F != 3 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 20 + 4 * (2*d + K*F + K + K*C + C);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + K * F;
    const float *fc_w = conv_b + K;
    const float *fc_b = fc_w + K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float xn[64];
    float conv_out[64][8];
    float pooled[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            xn[j] = (xi[j] - mean[j]) / std[j];
        }

        // conv1d with padding=1
        for (int t = 0; t < d; t++) {
            for (int kk = 0; kk < K; kk++) {
                float sum = conv_b[kk];
                for (int fi = 0; fi < F; fi++) {
                    int idx = t + fi - 1; // pad=1
                    float val = (idx >= 0 && idx < d) ? xn[idx] : 0.0f;
                    sum += val * conv_w[kk * F + fi];
                }
                conv_out[t][kk] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // global max pool
        for (int kk = 0; kk < K; kk++) {
            float mx = conv_out[0][kk];
            for (int t = 1; t < d; t++) if (conv_out[t][kk] > mx) mx = conv_out[t][kk];
            pooled[kk] = mx;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int kk = 0; kk < K; kk++) sum += pooled[kk] * fc_w[kk * C + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```