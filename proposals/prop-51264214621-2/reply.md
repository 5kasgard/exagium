```hypothesis
Family: label-cnn1d (1D CNN with global max pooling). The anomaly windows are 64-sample quantized sinusoids where anomalies are local (spike) or global (level shift, frequency change). A small 1D CNN can learn local temporal filters to detect spikes and frequency shifts, while global max pooling captures the most salient activation. This should outperform the linear model on accuracy with only ~1.5k multiply-adds per item, keeping CPU cost very low.
Failure signal: dev accuracy <= label-linear (≈90%) or instructions per item > 2× label-linear.
```
```python
"""label-cnn1d: 1D CNN with global max pooling for anomaly detection.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Weights format (little-endian):
  uint32 magic=0x434E4E31 ('CNN1'), d=64, C=2, K=3, OC=8
  float32 mean[d], std[d]
  float32 conv_w[OC*K], conv_b[OC]
  float32 fc_w[OC*C], fc_b[C]"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
OC, K = 8, 3          # out_channels, kernel_size
PADDING = 1           # keep length 64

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
    n, d = X.shape
    C = card["classes"]
    assert d == 64 and C == 2 and card["input"]["bytes"] == 64

    rng = np.random.default_rng(SEED)

    # per-position z-score (ordinal)
    mean = X.mean(axis=0).astype(np.float64)
    std = X.std(axis=0).astype(np.float64)
    std[std == 0] = 1.0
    Xn = (X.astype(np.float64) - mean) / std   # (n, 64)

    # parameters
    # conv: (OC, K)   input channels=1
    conv_w = (rng.normal(0, math.sqrt(2.0 / K), (OC, K)).astype(np.float32))
    conv_b = np.zeros(OC, np.float32)
    # fc: (OC, C)
    fc_w = (rng.normal(0, math.sqrt(2.0 / OC), (OC, C)).astype(np.float32))
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(x):   # x: (B, 64)
        # conv1d with padding=1
        B = x.shape[0]
        x_pad = np.pad(x, ((0,0),(PADDING,PADDING)), mode='constant')  # (B, 66)
        # manual convolution
        conv_out = np.zeros((B, OC, d), np.float32)
        for oc in range(OC):
            for k in range(K):
                conv_out[:, oc, :] += x_pad[:, k:k+d] * conv_w[oc, k]
        conv_out += conv_b.reshape(1, OC, 1)
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # global max pooling over time
        pooled = conv_out.max(axis=2)   # (B, OC)
        # fc
        logits = pooled @ fc_w + fc_b   # (B, C)
        return logits, pooled, conv_out

    def loss_grad(logits, y_idx):
        # softmax cross-entropy gradient
        B = logits.shape[0]
        max_logits = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(B), y_idx] -= 1.0
        return probs / B   # (B, C)

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = Xn[idx].astype(np.float32)   # (B, 64)
            yb = y[idx]
            logits, pooled, conv_out = forward(xb)
            g_logits = loss_grad(logits, yb)   # (B, C)

            # gradients
            g_fc_w = pooled.T @ g_logits + L2 * fc_w
            g_fc_b = g_logits.sum(axis=0)
            g_pooled = g_logits @ fc_w.T       # (B, OC)

            # max pooling gradient: route to max positions
            g_conv_out = np.zeros_like(conv_out)
            for b in range(xb.shape[0]):
                for oc in range(OC):
                    max_pos = np.argmax(conv_out[b, oc])
                    g_conv_out[b, oc, max_pos] = g_pooled[b, oc]

            # ReLU gradient
            g_conv_out[conv_out <= 0] = 0

            # conv gradients
            g_conv_w = np.zeros_like(conv_w)
            g_conv_b = g_conv_out.sum(axis=(0,2))
            x_pad = np.pad(xb, ((0,0),(PADDING,PADDING)), mode='constant')  # (B, 66)
            for oc in range(OC):
                for k in range(K):
                    g_conv_w[oc, k] = (x_pad[:, k:k+d] * g_conv_out[:, oc, :]).sum() + L2 * conv_w[oc, k]

            grads = [g_conv_w, g_conv_b, g_fc_w, g_fc_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # export weights
    conv_w, conv_b, fc_w, fc_b = params
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5I", magic, d, C, K, OC)
    body = (mean.astype("<f4").tobytes() +
            std.astype("<f4").tobytes() +
            conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            fc_w.astype("<f4").tobytes() +
            fc_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], C = hd[2], K = hd[3], OC = hd[4];
    if (d != 64 || C != 2 || K != 3 || OC != 8) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20 + 4L * (d * 2 + OC * K + OC + OC * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(wb + 20);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + OC * K;
    const float *fc_w = conv_b + OC;
    const float *fc_b = fc_w + OC * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float x_norm[64];
    float conv_out[8][64];
    float pooled[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // conv1d with padding=1
        for (int oc = 0; oc < OC; oc++) {
            for (int t = 0; t < d; t++) {
                float sum = conv_b[oc];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - 1; // padding=1
                    float val = (idx >= 0 && idx < d) ? x_norm[idx] : 0.0f;
                    sum += val * conv_w[oc * K + kk];
                }
                conv_out[oc][t] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // global max pooling
        for (int oc = 0; oc < OC; oc++) {
            float mx = conv_out[oc][0];
            for (int t = 1; t < d; t++) if (conv_out[oc][t] > mx) mx = conv_out[oc][t];
            pooled[oc] = mx;
        }

        // fc
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int oc = 0; oc < OC; oc++) sum += pooled[oc] * fc_w[oc * C + c];
            logits[c] = sum;
        }

        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```