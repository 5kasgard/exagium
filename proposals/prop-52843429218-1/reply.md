```hypothesis
Family: label-conv1d. A tiny 1D CNN (8 filters, kernel=3, stride=1, padding=1) with ReLU, global average pooling, and a linear head. The sinusoidal signal has strong local temporal structure; anomalies (spikes, level shifts, frequency changes) break this structure in ways that per-byte linear models miss. Convolutions capture these local patterns efficiently. If dev accuracy does not exceed label-linear by >1% absolute, the added complexity is not justified.
```
```python
"""label-conv1d: tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: input(64) -> Conv1d(8 filters, k=3, pad=1) -> ReLU -> GlobalAvgPool -> Linear(2)
Deterministic training with fixed seed, Adam, L2. Exports weights as flat binary blob."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
N_FILTERS = 8
KERNEL = 3
PADDING = 1
IN_CH = 1
OUT_CH = N_FILTERS
SEQ_LEN = 64
CLASSES = 2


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
    assert d == SEQ_LEN

    rng = np.random.default_rng(SEED)

    # Normalize input to roughly [-1, 1] using training statistics
    Xf = X.astype(np.float32)
    mu = Xf.mean(axis=0, keepdims=True)
    sd = Xf.std(axis=0, keepdims=True) + 1e-6
    Xn = (Xf - mu) / sd  # per-position z-score

    # Initialize weights
    # Conv: [OUT_CH, IN_CH, KERNEL]
    W_conv = rng.normal(0, math.sqrt(2.0 / (IN_CH * KERNEL)), (OUT_CH, IN_CH, KERNEL)).astype(np.float32)
    b_conv = np.zeros(OUT_CH, dtype=np.float32)
    # Linear: [CLASSES, OUT_CH]
    W_lin = rng.normal(0, math.sqrt(2.0 / OUT_CH), (CLASSES, OUT_CH)).astype(np.float32)
    b_lin = np.zeros(CLASSES, dtype=np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(x):
        # x: [B, SEQ_LEN]
        B = x.shape[0]
        # Pad
        xp = np.pad(x, ((0, 0), (PADDING, PADDING)), mode='constant')
        # Conv
        out = np.zeros((B, SEQ_LEN, OUT_CH), dtype=np.float32)
        for i in range(SEQ_LEN):
            patch = xp[:, i:i+KERNEL, None]  # [B, KERNEL, 1]
            out[:, i] = (patch * W_conv[None]).sum(axis=(1, 2)) + b_conv
        # ReLU
        out = np.maximum(out, 0)
        # Global average pool
        pooled = out.mean(axis=1)  # [B, OUT_CH]
        # Linear
        logits = pooled @ W_lin.T + b_lin  # [B, CLASSES]
        return logits, out, pooled

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = Xn[idx]
            yb = y[idx]

            logits, conv_out, pooled = forward(xb)
            g_logits = softmax_grad(logits, yb)  # [B, CLASSES]

            # Linear grads
            g_W_lin = g_logits.T @ pooled + L2 * W_lin
            g_b_lin = g_logits.sum(axis=0)

            # Pool grad -> conv_out grad
            g_pooled = g_logits @ W_lin  # [B, OUT_CH]
            g_conv_out = g_pooled[:, None, :] / SEQ_LEN  # [B, 1, OUT_CH]
            # ReLU grad
            g_conv_out = g_conv_out * (conv_out > 0)

            # Conv grads
            g_W_conv = np.zeros_like(W_conv)
            g_b_conv = np.zeros_like(b_conv)
            xp = np.pad(xb, ((0, 0), (PADDING, PADDING)), mode='constant')
            for i in range(SEQ_LEN):
                patch = xp[:, i:i+KERNEL, None]  # [B, KERNEL, 1]
                g_i = g_conv_out[:, i, :]  # [B, OUT_CH]
                g_W_conv += (patch * g_i[:, None, :]).sum(axis=0) + L2 * W_conv
                g_b_conv += g_i.sum(axis=0)

            grads = [g_W_conv, g_b_conv, g_W_lin, g_b_lin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    # Format: magic, d, N_FILTERS, KERNEL, CLASSES,
    # mu[d], sd[d], W_conv[OUT_CH][IN_CH][KERNEL], b_conv[OUT_CH], W_lin[CLASSES][OUT_CH], b_lin[CLASSES]
    magic = 0x43314443  # "CD1C" little-endian
    blob = struct.pack("<5i", magic, d, N_FILTERS, KERNEL, CLASSES)
    blob += mu.astype("<f4").tobytes()
    blob += sd.astype("<f4").tobytes()
    blob += W_conv.astype("<f4").tobytes()
    blob += b_conv.astype("<f4").tobytes()
    blob += W_lin.astype("<f4").tobytes()
    blob += b_lin.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(blob)


if __name__ == "__main__":
    main()
```
```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * 1D Conv (8 filters, k=3, pad=1) -> ReLU -> GlobalAvgPool -> Linear(2)
 * Input: 64 bytes per record. Output: 1 byte class (0 or 1). */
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
    if (nw < 20 || hd[0] != 0x43314443) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 3 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }

    // Expected size: 5*4 + d*4*2 + F*K*4 + F*4 + C*F*4 + C*4
    long expected = 20L + 8L*d + 4L*F*K + 4L*F + 4L*C*F + 4L*C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *mu = p; p += d;
    const float *sd = p; p += d;
    const float *W_conv = p; p += (long)F * K;
    const float *b_conv = p; p += F;
    const float *W_lin = p; p += (long)C * F;
    const float *b_lin = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Temporary buffers
    float *xpad = malloc(sizeof(float) * (d + 2));  // padded input
    float *conv_out = malloc(sizeof(float) * d * F);
    float *pooled = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize and pad
        for (int j = 0; j < d; j++) {
            xpad[j + 1] = ((float)xi[j] - mu[j]) / sd[j];
        }
        xpad[0] = 0.0f;
        xpad[d + 1] = 0.0f;

        // Conv1d
        for (int t = 0; t < d; t++) {
            for (int f = 0; f < F; f++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    sum += xpad[t + kk] * W_conv[(long)f * K + kk];
                }
                conv_out[(long)t * F + f] = sum > 0.0f ? sum : 0.0f;  // ReLU
            }
        }

        // Global average pool
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int t = 0; t < d; t++) {
                sum += conv_out[(long)t * F + f];
            }
            pooled[f] = sum / d;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < F; f++) {
                sum += pooled[f] * W_lin[(long)c * F + f];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```