```hypothesis
Family: label-conv1d – a tiny 1D convolution (8 filters, kernel 3) with ReLU, global max-pooling, and a 2-class linear head.
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that a small convolutional filter can detect better than a linear model which only sees per-position independent contributions.
Failure: If dev accuracy does not exceed label-linear, the model is either too small or the anomalies are not sufficiently local.
```
```python
"""label-conv1d: 1D convolution + max-pooling + linear for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights: magic 0x434F4E31, d=64, K=8, F=3, C=2; float32 mean[64], std[64], conv_w[K][F], conv_b[K], out_w[C][K], out_b[C]."""
import json, math, struct, sys

import numpy as np

K, F, C = 8, 3, 2
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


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
    rng = np.random.default_rng(SEED)

    # per-position z-score normalization
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = (X.astype(np.float32) - mu) / sd  # (n, d)

    # parameters
    conv_w = (rng.uniform(-1, 1, (K, F)) * math.sqrt(6.0 / F)).astype(np.float32)
    conv_b = np.zeros(K, np.float32)
    out_w = (rng.uniform(-1, 1, (C, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    out_b = np.zeros(C, np.float32)
    params = [conv_w, conv_b, out_w, out_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xn.shape[0]
    L_out = d - F + 1

    def forward(batch):
        # batch: (b, d)
        b = batch.shape[0]
        # convolution
        conv_out = np.zeros((b, K, L_out), np.float32)
        for k in range(K):
            for f in range(F):
                conv_out[:, k, :] += batch[:, f:f+L_out] * conv_w[k, f]
        conv_out += conv_b.reshape(1, K, 1)
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # global max pooling
        pooled = conv_out.max(axis=2)  # (b, K)
        # linear
        logits = pooled @ out_w.T + out_b  # (b, C)
        return logits, pooled, conv_out

    def backward(batch, pooled, conv_out, grad_logits):
        b = batch.shape[0]
        # grad_out_w, grad_out_b
        grad_out_w = grad_logits.T @ pooled + L2 * out_w
        grad_out_b = grad_logits.sum(axis=0)
        # grad_pooled
        grad_pooled = grad_logits @ out_w  # (b, K)
        # grad_conv_out (after max pooling)
        grad_conv_out = np.zeros_like(conv_out)
        # find max indices per filter per sample
        max_idx = conv_out.argmax(axis=2)  # (b, K)
        for i in range(b):
            for k in range(K):
                grad_conv_out[i, k, max_idx[i, k]] = grad_pooled[i, k]
        # ReLU gradient
        grad_conv_out *= (conv_out > 0)
        # grad_conv_w, grad_conv_b
        grad_conv_w = np.zeros_like(conv_w)
        grad_conv_b = np.zeros_like(conv_b)
        for k in range(K):
            for f in range(F):
                grad_conv_w[k, f] = (grad_conv_out[:, k, :] * batch[:, f:f+L_out]).sum() + L2 * conv_w[k, f]
            grad_conv_b[k] = grad_conv_out[:, k, :].sum()
        # grad_batch (not needed further)
        return [grad_conv_w, grad_conv_b, grad_out_w, grad_out_b]

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            batch = Xn[idx]
            yy = y[idx]
            logits, pooled, conv_out = forward(batch)
            # softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = probs.astype(np.float32) / len(yy)
            grads = backward(batch, pooled, conv_out, grad_logits)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # pack weights
    magic = 0x434F4E31
    out = struct.pack("<5i", magic, d, K, F, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += out_w.astype("<f4").tobytes()
    out += out_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: one byte class (0/1). */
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x434F4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (d != 64 || K != 8 || F != 3 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20 + 4L * (2L * d + (long)K * F + K + (long)C * K + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *sd = mean + d;
    const float *conv_w = sd + d;
    const float *conv_b = conv_w + (long)K * F;
    const float *out_w = conv_b + K;
    const float *out_b = out_w + (long)C * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float norm[64];
    float conv_out[8][62];  // K x (d-F+1)
    float pooled[8];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) norm[j] = (xi[j] - mean[j]) / sd[j];
        // convolution + ReLU
        for (int kk = 0; kk < K; kk++) {
            float bias = conv_b[kk];
            for (int p = 0; p < d - F + 1; p++) {
                float acc = bias;
                for (int f = 0; f < F; f++) acc += norm[p + f] * conv_w[kk * F + f];
                conv_out[kk][p] = acc > 0.0f ? acc : 0.0f;
            }
        }
        // global max pooling
        for (int kk = 0; kk < K; kk++) {
            float m = conv_out[kk][0];
            for (int p = 1; p < d - F + 1; p++) if (conv_out[kk][p] > m) m = conv_out[kk][p];
            pooled[kk] = m;
        }
        // linear
        for (int c = 0; c < C; c++) {
            float acc = out_b[c];
            for (int kk = 0; kk < K; kk++) acc += pooled[kk] * out_w[c * K + kk];
            scores[c] = acc;
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```