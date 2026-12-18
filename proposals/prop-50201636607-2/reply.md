```hypothesis
A tiny 1D CNN (8 filters, kernel=3, ReLU, global max‑pool, linear) captures local temporal patterns
(spikes, level shifts, frequency changes) that a linear per‑byte model misses. The convolution shares
weights across time, giving translation invariance for anomalies anywhere in the 64‑sample window.
Global max‑pooling condenses the feature maps to 8 numbers, keeping inference extremely cheap.
If dev accuracy does not beat label‑linear, the anomalies are not locally distinctive or the model
is too small to separate them from noise.
```
```python
"""1D CNN for anomaly detection on 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Exports: magic, d, nf, ks, C, mean, std, conv_w[nf,ks], conv_b[nf], fc_w[C,nf], fc_b[C] as float32 LE."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
N_FILTERS = 8
KERNEL_SIZE = 3
PADDING = 1  # same length

rng = np.random.default_rng(SEED)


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
    assert d == 64 and C == 2

    # Global normalization
    Xf = X.astype(np.float64)
    mean = Xf.mean()
    std = Xf.std() or 1.0
    Xn = (Xf - mean) / std  # (n, 64)

    # Initialize weights
    # conv: (nf, ks)
    scale = math.sqrt(6.0 / (KERNEL_SIZE * 1))
    conv_w = rng.uniform(-scale, scale, (N_FILTERS, KERNEL_SIZE)).astype(np.float32)
    conv_b = np.zeros(N_FILTERS, np.float32)
    # fc: (C, nf)
    scale2 = math.sqrt(6.0 / N_FILTERS)
    fc_w = rng.uniform(-scale2, scale2, (C, N_FILTERS)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    def forward_batch(xb):  # xb: (b, 64) float32 normalized
        b = xb.shape[0]
        # conv with padding=1
        # output: (b, nf, 64)
        out = np.zeros((b, N_FILTERS, 64), np.float32)
        for f in range(N_FILTERS):
            w = conv_w[f]
            bias = conv_b[f]
            # vectorized convolution
            # pad left and right with zeros
            padded = np.pad(xb, ((0,0),(1,1)), mode='constant')  # (b, 66)
            for k in range(KERNEL_SIZE):
                out[:, f, :] += padded[:, k:k+64] * w[k]
            out[:, f, :] += bias
        # ReLU
        np.maximum(out, 0, out=out)
        # global max pool over time -> (b, nf)
        pooled = out.max(axis=2)
        # linear
        logits = pooled @ fc_w.T + fc_b  # (b, C)
        return logits, out, pooled

    def softmax_cross_entropy(logits, yb):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(len(yb)), yb] + 1e-12).mean()
        # gradient of loss w.r.t logits
        grad = probs.copy()
        grad[np.arange(len(yb)), yb] -= 1.0
        grad /= len(yb)
        return loss, grad, probs

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = Xn[idx].astype(np.float32)
            yb = y[idx]
            logits, conv_out, pooled = forward_batch(xb)
            loss, grad_logits, _ = softmax_cross_entropy(logits, yb)
            # backprop
            # fc gradients
            grad_fc_w = grad_logits.T @ pooled + L2 * fc_w
            grad_fc_b = grad_logits.sum(axis=0)
            # pooled gradients
            grad_pooled = grad_logits @ fc_w  # (b, nf)
            # max pool gradients: route to max positions
            grad_conv_out = np.zeros_like(conv_out)
            for f in range(N_FILTERS):
                max_pos = conv_out[:, f, :].argmax(axis=1)
                for i in range(len(idx)):
                    grad_conv_out[i, f, max_pos[i]] = grad_pooled[i, f]
            # ReLU gradient
            grad_conv_out[conv_out <= 0] = 0.0
            # conv gradients
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            padded = np.pad(xb, ((0,0),(1,1)), mode='constant')  # (b, 66)
            for f in range(N_FILTERS):
                for k in range(KERNEL_SIZE):
                    grad_conv_w[f, k] = (grad_conv_out[:, f, :] * padded[:, k:k+64]).sum() + L2 * conv_w[f, k]
                grad_conv_b[f] = grad_conv_out[:, f, :].sum()
            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Export weights
    # magic, d, nf, ks, C
    header = struct.pack("<5i", 0x414E4F4D, d, N_FILTERS, KERNEL_SIZE, C)
    # mean, std as float32
    body = struct.pack("<2f", float(mean), float(std))
    body += conv_w.astype("<f4").tobytes()
    body += conv_b.astype("<f4").tobytes()
    body += fc_w.astype("<f4").tobytes()
    body += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```
```c
/* 1D CNN inference for anomaly detection: ./infer weights.bin in.rec N */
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
    if (hd[0] != 0x414E4F4D) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], nf = hd[2], ks = hd[3], C = hd[4];
    if (d != 64 || nf != 8 || ks != 3 || C != 2) { fprintf(stderr, "bad architecture\n"); return 3; }
    long expected = 20 + (2 + nf*ks + nf + C*nf + C) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *fp = (const float *)(wb + 20);
    float mean = fp[0], std = fp[1];
    const float *conv_w = fp + 2;
    const float *conv_b = conv_w + nf * ks;
    const float *fc_w = conv_b + nf;
    const float *fc_b = fc_w + C * nf;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(sizeof(float) * nf * d);
    float *pooled = malloc(sizeof(float) * nf);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize and store in a local float array
        float xn[64];
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mean) / std;

        // Convolution with padding=1 (zero)
        for (int f = 0; f < nf; f++) {
            const float *w = conv_w + f * ks;
            float bias = conv_b[f];
            for (int t = 0; t < d; t++) {
                float sum = bias;
                for (int kk = 0; kk < ks; kk++) {
                    int idx = t - 1 + kk; // padding 1
                    if (idx >= 0 && idx < d) sum += xn[idx] * w[kk];
                }
                // ReLU
                conv_out[f * d + t] = sum > 0 ? sum : 0;
            }
        }

        // Global max pooling
        for (int f = 0; f < nf; f++) {
            float mx = conv_out[f * d];
            for (int t = 1; t < d; t++) {
                float v = conv_out[f * d + t];
                if (v > mx) mx = v;
            }
            pooled[f] = mx;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < nf; f++) sum += pooled[f] * fc_w[c * nf + f];
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(wb); free(x); free(conv_out); free(pooled); free(logits);
    return 0;
}
```