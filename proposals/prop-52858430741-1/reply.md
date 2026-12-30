```hypothesis
Family: label-cnn1d (1D CNN with global average pooling).  
Why: The anomaly task involves 64-sample quantized sinusoids where anomalies (spikes, level shifts, frequency changes) create local or global pattern deviations. A tiny 1D CNN (8 filters, kernel 5) can learn translation-invariant detectors for such deviations, while global average pooling aggregates evidence across the window. Per-position normalization (mean/std from training) handles the non-stationary sinusoid baseline. This model has ~2600 multiply-adds per item, far cheaper than the current best (51793 insn), and should exceed label-linear's accuracy by capturing local non-linear interactions.  
Failure signal: If dev accuracy stays below 0.98 or instructions exceed 10000, the architecture is insufficient or too costly.
```

```python
"""1D CNN family for fixed-size byte items: per-position z-score, conv1d (8 filters, kernel 5),
ReLU, global average pooling, linear classifier. Deterministic (seed 1), Adam, L2 1e-4.
Exports: magic 0x434E4E31, d, kernel, filters, C; float32 mean[d], std[d],
conv_w[filters][kernel], conv_b[filters], fc_w[filters][C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
FILTERS = 8
KERNEL = 5
PADDING = KERNEL // 2  # same padding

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
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # per-position normalization
    Xf = X.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std

    # split last 20% for validation (file order)
    val_split = int(0.8 * n)
    X_tr, X_val = Xn[:val_split], Xn[val_split:]
    y_tr, y_val = y[:val_split], y[val_split:]
    n_tr = X_tr.shape[0]

    # He init for conv, Xavier for fc
    conv_w = rng.normal(0, math.sqrt(2.0 / KERNEL), (FILTERS, KERNEL)).astype(np.float32)
    conv_b = np.zeros(FILTERS, np.float32)
    fc_w = rng.normal(0, math.sqrt(2.0 / FILTERS), (FILTERS, C)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(x):
        # x: (B, d)
        B = x.shape[0]
        # conv: (B, d, FILTERS)
        conv_out = np.zeros((B, d, FILTERS), np.float32)
        for f in range(FILTERS):
            for k in range(KERNEL):
                idx = k - PADDING
                if idx < 0:
                    # left padding: zero
                    conv_out[:idx, :, f] += 0
                elif idx >= d:
                    # right padding: zero
                    conv_out[idx:, :, f] += 0
                else:
                    conv_out[:, idx, f] += x[:, k] * conv_w[f, k]
            conv_out[:, :, f] += conv_b[f]
        # ReLU
        h = np.maximum(conv_out, 0)
        # global average pooling
        pooled = h.mean(axis=1)  # (B, FILTERS)
        # linear
        logits = pooled @ fc_w + fc_b
        return logits, pooled, h

    def softmax_grad(logits, y_true):
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_true)), y_true] -= 1.0
        return probs / len(y_true)

    for epoch in range(EPOCHS):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_tr[idx], y_tr[idx]
            logits, pooled, h = forward(xb)
            g_logits = softmax_grad(logits, yb)  # (B, C)
            # fc gradients
            g_fc_w = pooled.T @ g_logits + L2 * fc_w
            g_fc_b = g_logits.sum(axis=0)
            # pooled gradients
            g_pooled = g_logits @ fc_w.T  # (B, FILTERS)
            # ReLU mask
            g_h = (g_pooled[:, None, :] / d) * (h > 0)  # (B, d, FILTERS)
            # conv gradients
            g_conv_w = np.zeros_like(conv_w)
            g_conv_b = np.zeros_like(conv_b)
            for f in range(FILTERS):
                g_conv_b[f] = g_h[:, :, f].sum(axis=0)
                for k in range(KERNEL):
                    idx_k = k - PADDING
                    if 0 <= idx_k < d:
                        g_conv_w[f, k] = (xb[:, idx_k] * g_h[:, idx_k, f]).sum() + L2 * conv_w[f, k]
            grads = [g_conv_w, g_conv_b, g_fc_w, g_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # final validation accuracy (for info)
    logits_val, _, _ = forward(X_val)
    acc = (logits_val.argmax(axis=1) == y_val).mean()
    print(f"val acc: {acc:.4f}", file=sys.stderr)

    # export weights
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5i", magic, d, KERNEL, FILTERS, C)
    body = (
        mean.astype("<f4").tobytes() +
        std.astype("<f4").tobytes() +
        conv_w.astype("<f4").tobytes() +
        conv_b.astype("<f4").tobytes() +
        fc_w.astype("<f4").tobytes() +
        fc_b.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* 1D CNN inference: ./infer weights.bin in.rec N
 * Input record: d bytes (quantized). Output: one byte class (0/1). */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], KERNEL = hd[2], FILTERS = hd[3], C = hd[4];
    int PADDING = KERNEL / 2;
    long expected = 20L + (long)d * 2 * 4 + (long)FILTERS * KERNEL * 4 + (long)FILTERS * 4 + (long)FILTERS * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)FILTERS * KERNEL;
    const float *fc_w = conv_b + FILTERS;
    const float *fc_b = fc_w + (long)FILTERS * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *h = malloc(d * FILTERS * sizeof(float));
    float *pooled = malloc(FILTERS * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            xn[j] = (xi[j] - mean[j]) / std[j];
        }

        // conv + ReLU
        for (int f = 0; f < FILTERS; f++) {
            const float *w = conv_w + f * KERNEL;
            float b = conv_b[f];
            for (int p = 0; p < d; p++) {
                float sum = b;
                for (int kk = 0; kk < KERNEL; kk++) {
                    int idx = p + kk - PADDING;
                    if (idx >= 0 && idx < d) {
                        sum += xn[idx] * w[kk];
                    }
                }
                h[p * FILTERS + f] = sum > 0 ? sum : 0;
            }
        }

        // global average pooling
        for (int f = 0; f < FILTERS; f++) {
            float sum = 0;
            for (int p = 0; p < d; p++) sum += h[p * FILTERS + f];
            pooled[f] = sum / d;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < FILTERS; f++) {
                sum += pooled[f] * fc_w[f * C + c];
            }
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