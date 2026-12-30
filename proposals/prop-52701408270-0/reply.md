```hypothesis
Family: label-cnn1d — a tiny 1D CNN (8 filters, kernel 3, ReLU, global max-pool, linear head) on per-position z-scored bytes.
Why: anomalies are local (spike) or change the waveform (level shift, frequency); a 3-sample kernel sees derivative-like features that a linear per-position model misses.
Failure sign: dev accuracy ≤ label-linear (≈90%) or inference > 2× label-linear cycles.
```
```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score -> Conv1d(8 filters, kernel=3, pad=1) -> ReLU -> GlobalMaxPool -> Linear(2).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)). Deterministic seed=1."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
FILTERS, KERNEL = 8, 3
PAD = KERNEL // 2  # 1


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]  # 64
    C = card["classes"]         # 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # per-position z-score
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = ((X - mu) / sd).astype(np.float32)  # (n, d)

    # weights
    W_conv = rng.normal(0, math.sqrt(2.0 / (KERNEL * 1)), (FILTERS, KERNEL)).astype(np.float32)
    b_conv = np.zeros(FILTERS, np.float32)
    W_fc = rng.normal(0, math.sqrt(2.0 / FILTERS), (FILTERS, C)).astype(np.float32)
    b_fc = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(x):
        # x: (B, d)
        B = x.shape[0]
        # pad
        xp = np.pad(x, ((0, 0), (PAD, PAD)), mode='constant')  # (B, d+2)
        # conv
        conv_out = np.zeros((B, d, FILTERS), np.float32)
        for f in range(FILTERS):
            for k in range(KERNEL):
                conv_out[:, :, f] += xp[:, k:k + d] * W_conv[f, k]
        conv_out += b_conv
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # global max pool
        pooled = conv_out.max(axis=1)  # (B, FILTERS)
        # linear
        logits = pooled @ W_fc + b_fc
        return logits, pooled, conv_out

    def loss_grad(logits, y):
        # softmax + cross-entropy gradient
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(y)), y] -= 1.0
        return probs / len(y)  # (B, C)

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = Xn[idx], y[idx]
            logits, pooled, conv_out = forward(xb)
            g_logits = loss_grad(logits, yb)  # (B, C)

            # fc grads
            g_W_fc = pooled.T @ g_logits + L2 * W_fc
            g_b_fc = g_logits.sum(axis=0)

            # pool grad -> conv_out grad
            g_pooled = g_logits @ W_fc.T  # (B, FILTERS)
            g_conv = np.zeros_like(conv_out)
            for b in range(xb.shape[0]):
                for f in range(FILTERS):
                    max_pos = np.argmax(conv_out[b, :, f])
                    g_conv[b, max_pos, f] = g_pooled[b, f]

            # ReLU grad
            g_conv[conv_out == 0] = 0

            # conv grads
            g_W_conv = np.zeros_like(W_conv)
            g_b_conv = np.zeros_like(b_conv)
            xp = np.pad(xb, ((0, 0), (PAD, PAD)), mode='constant')
            for f in range(FILTERS):
                g_b_conv[f] = g_conv[:, :, f].sum()
                for k in range(KERNEL):
                    g_W_conv[f, k] = (g_conv[:, :, f] * xp[:, k:k + d]).sum()
            g_W_conv += L2 * W_conv

            grads = [g_W_conv, g_b_conv, g_W_fc, g_b_fc]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights: magic, d, FILTERS, C, KERNEL, mu[d], sd[d], W_conv[FILTERS,KERNEL], b_conv[FILTERS], W_fc[FILTERS,C], b_fc[C]
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5i", magic, d, FILTERS, C, KERNEL)
    body = (mu.tobytes() + sd.tobytes() +
            W_conv.astype("<f4").tobytes() + b_conv.astype("<f4").tobytes() +
            W_fc.astype("<f4").tobytes() + b_fc.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Weights layout (little-endian):
 *   int32 magic=0x434E4E31, d, F, C, K
 *   float32 mu[d], sd[d]
 *   float32 W_conv[F][K], b_conv[F]
 *   float32 W_fc[F][C], b_fc[C]
 * Input record: d bytes. Output: 1 byte class (argmax). */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], C = hd[3], K = hd[4];
    if (C < 1 || C > 256 || K != 3) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * (d + d + (long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *W_conv = sd + d;
    const float *b_conv = W_conv + (long)F * K;
    const float *W_fc = b_conv + F;
    const float *b_fc = W_fc + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * d * F);
    float *pooled = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) norm[j] = (xi[j] - mu[j]) / sd[j];

        // conv1d with padding=1 (zero pad)
        for (int f = 0; f < F; f++) {
            const float *w = W_conv + f * K;
            float bias = b_conv[f];
            for (int t = 0; t < d; t++) {
                float sum = bias;
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - 1; // pad left by 1
                    if (idx >= 0 && idx < d) sum += norm[idx] * w[kk];
                }
                conv_out[t * F + f] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // global max pool
        for (int f = 0; f < F; f++) {
            float mx = conv_out[f];
            for (int t = 1; t < d; t++) {
                float v = conv_out[t * F + f];
                if (v > mx) mx = v;
            }
            pooled[f] = mx;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * W_fc[f * C + c];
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