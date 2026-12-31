```hypothesis
Family: label-conv1d — a tiny 1D CNN (8 filters, kernel 5, global average pooling, linear head).
Why: Anomalies (spikes, level shifts, frequency changes) are translation-invariant local/periodic patterns; weight-sharing convolutions capture them with far fewer parameters (68 vs ~33k) and better generalization than per-position lookup tables.
Failure signal: Dev accuracy ≤ label-linear baseline, or CPU cost per item > 2× label-linear.
```

```python
"""label-conv1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: input(64) → norm → Conv1D(8 filters, kernel=5, padding=same) → ReLU → GlobalAvgPool → Linear(2) → logits.
Training: Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)), seed=1, deterministic.
Export: magic=0x434F4E56, d, F, K, C; float32 mean, std, conv_w[F][K], conv_b[F], fc_w[F][C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

F, K, SEED = 8, 5, 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100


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
    C = card["classes"]
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # Global normalization
    xf = X.astype(np.float32)
    mean = xf.mean()
    std = xf.std() or 1.0
    xf = (xf - mean) / std  # (n, d)

    # Parameters
    # Conv: (F, K)
    scale = math.sqrt(6.0 / K)
    conv_w = (rng.uniform(-1, 1, (F, K)) * scale).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    # FC: (F, C)
    scale2 = math.sqrt(6.0 / F)
    fc_w = (rng.uniform(-1, 1, (F, C)) * scale2).astype(np.float32)
    fc_b = np.zeros(C, np.float32)
    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    pad = K // 2
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = xf[idx]           # (b, d)
            yb = y[idx]            # (b,)

            # Pad
            xp = np.pad(xb, ((0, 0), (pad, pad)), mode='constant')  # (b, d+2*pad)

            # Conv1D: (b, d, F)
            conv_out = np.zeros((len(idx), d, F), np.float32)
            for f in range(F):
                w = conv_w[f]      # (K,)
                for k in range(K):
                    conv_out[:, :, f] += xp[:, k:k+d] * w[k]
                conv_out[:, :, f] += conv_b[f]

            # ReLU
            h = np.maximum(conv_out, 0.0)

            # Global average pool: (b, F)
            pooled = h.mean(axis=1)

            # FC
            logits = pooled @ fc_w + fc_b  # (b, C)

            # Softmax + cross-entropy gradient
            logits = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            grad_logits = (probs / len(yb)).astype(np.float32)  # (b, C)

            # FC gradients
            grad_fc_w = pooled.T @ grad_logits + L2 * fc_w       # (F, C)
            grad_fc_b = grad_logits.sum(axis=0)                  # (C,)

            # Backprop through pool: (b, d, F)
            grad_pooled = grad_logits @ fc_w.T                   # (b, F)
            grad_h = grad_pooled[:, None, :] / d                 # (b, 1, F) broadcast to (b, d, F)

            # ReLU gradient
            grad_conv = grad_h * (conv_out > 0)

            # Conv gradients
            grad_conv_w = np.zeros((F, K), np.float32)
            grad_conv_b = np.zeros(F, np.float32)
            for f in range(F):
                grad_conv_b[f] = grad_conv[:, :, f].sum()
                for k in range(K):
                    grad_conv_w[f, k] = (grad_conv[:, :, f] * xp[:, k:k+d]).sum()
            grad_conv_w += L2 * conv_w

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    # magic, d, F, K, C
    header = struct.pack("<5i", 0x434F4E56, d, F, K, C)
    body = (
        np.array([mean, std], dtype=np.float32).tobytes() +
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
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0/1). */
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
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 5 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20 + 4L * (2 + F * K + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    float mean = p[0], std = p[1]; p += 2;
    const float *conv_w = p; p += F * K;
    const float *conv_b = p; p += F;
    const float *fc_w = p; p += F * C;
    const float *fc_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xpad = malloc((d + 4) * sizeof(float));  // padded input
    float *conv_out = malloc(d * F * sizeof(float)); // conv output before ReLU
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    int pad = K / 2;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize and pad
        for (int j = 0; j < pad; j++) xpad[j] = (0 - mean) / std; // constant padding with normalized 0
        for (int j = 0; j < d; j++) xpad[pad + j] = (xi[j] - mean) / std;
        for (int j = 0; j < pad; j++) xpad[pad + d + j] = (0 - mean) / std;

        // Conv1D + ReLU, accumulate pool sum
        for (int f = 0; f < F; f++) pooled[f] = 0.0f;
        for (int j = 0; j < d; j++) {
            for (int f = 0; f < F; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    sum += xpad[j + kk] * conv_w[f * K + kk];
                }
                float h = sum > 0.0f ? sum : 0.0f;
                pooled[f] += h;
            }
        }
        for (int f = 0; f < F; f++) pooled[f] /= d;

        // FC
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * fc_w[f * C + c];
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```