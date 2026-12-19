```hypothesis
Family: label-cnn1d — a tiny 1D CNN (8 filters, kernel 5) with global average pooling and a linear head.
Why: Anomalies (spikes, level shifts, frequency changes) are local temporal patterns; a small convolutional layer can detect them more efficiently than a per-position linear model. The model stays lightweight (≈2k parameters) and inference is a few hundred FLOPs per window.
Failure signal: If dev accuracy does not beat label-linear by ≥1 pp, the extra complexity is not justified.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Architecture: per-position z-score normalization -> Conv1D(1->8, kernel=5, ReLU) -> GlobalAvgPool -> Linear(8->2).
Exported weights: magic 0x434E4E31, d, k, F, C; float32 mean[d], std[d], W_conv[F][k], b_conv[F], W_fc[F][C], b_fc[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
KERNEL = 5
FILTERS = 8
CLASSES = 2
LR, L2, BATCH, EPOCHS = 1e-2, 1e-4, 64, 50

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
    assert d == 64 and card["classes"] == 2

    rng = np.random.default_rng(SEED)

    # per-position normalization on full training set
    mean = X.mean(axis=0).astype(np.float32)
    std  = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Xn = (X.astype(np.float32) - mean) / std   # (n, d)

    # initialize weights
    W_conv = (rng.normal(0, math.sqrt(2.0 / KERNEL), (FILTERS, KERNEL))).astype(np.float32)
    b_conv = np.zeros(FILTERS, np.float32)
    W_fc   = (rng.normal(0, math.sqrt(2.0 / FILTERS), (FILTERS, CLASSES))).astype(np.float32)
    b_fc   = np.zeros(CLASSES, np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    state  = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xn.shape[0]
    steps_per_epoch = (n + BATCH - 1) // BATCH
    t = 0
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = Xn[idx]          # (b, d)
            yy = y[idx]          # (b,)

            # forward: conv -> ReLU -> global avg pool -> linear
            b = x.shape[0]
            # conv valid: (b, d-K+1, F)
            conv_out = np.zeros((b, d - KERNEL + 1, FILTERS), np.float32)
            for f in range(FILTERS):
                for k in range(KERNEL):
                    conv_out[:, :, f] += x[:, k:k+d-KERNEL+1] * W_conv[f, k]
                conv_out[:, :, f] += b_conv[f]
            h = np.maximum(conv_out, 0)                 # ReLU
            pool = h.mean(axis=1)                       # (b, F)
            logits = pool @ W_fc + b_fc                 # (b, C)

            # softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            grad_logits = probs / b                      # (b, C)

            # backward
            grad_W_fc = pool.T @ grad_logits + L2 * W_fc
            grad_b_fc = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ W_fc.T              # (b, F)
            grad_h = grad_pool[:, None, :] / (d - KERNEL + 1)  # (b, 1, F)
            grad_h[h == 0] = 0.0                          # ReLU derivative

            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            for f in range(FILTERS):
                for k in range(KERNEL):
                    grad_W_conv[f, k] = (x[:, k:k+d-KERNEL+1] * grad_h[:, :, f]).sum() + L2 * W_conv[f, k]
                grad_b_conv[f] = grad_h[:, :, f].sum()

            grads = [grad_W_conv, grad_b_conv, grad_W_fc, grad_b_fc]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5i", magic, d, KERNEL, FILTERS, CLASSES)
    body = (mean.tobytes() + std.tobytes() +
            W_conv.tobytes() + b_conv.tobytes() +
            W_fc.tobytes() + b_fc.tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weight format (little-endian):
 *   int32 magic=0x434E4E31, d, k, F, C
 *   float32 mean[d], std[d]
 *   float32 W_conv[F][k], b_conv[F], W_fc[F][C], b_fc[C] */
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
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], k = hd[2], F = hd[3], C = hd[4];
    if (d != 64 || k != 5 || F != 8 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20 + 4L*(d + d + F*k + F + F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + F*k;
    const float *W_fc = b_conv + F;
    const float *b_fc = W_fc + F*C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *conv_out = malloc((d - k + 1) * F * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++)
            xn[j] = (xi[j] - mean[j]) / std[j];

        // conv valid + ReLU
        for (int f = 0; f < F; f++) {
            const float *wf = W_conv + f*k;
            float bias = b_conv[f];
            for (int t = 0; t <= d - k; t++) {
                float acc = bias;
                for (int kk = 0; kk < k; kk++)
                    acc += xn[t+kk] * wf[kk];
                conv_out[t*F + f] = acc > 0 ? acc : 0;
            }
        }

        // global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int t = 0; t <= d - k; t++)
                sum += conv_out[t*F + f];
            pool[f] = sum / (d - k + 1);
        }

        // linear
        for (int c = 0; c < C; c++) {
            float acc = b_fc[c];
            for (int f = 0; f < F; f++)
                acc += pool[f] * W_fc[f*C + c];
            logits[c] = acc;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++)
            if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```