```hypothesis
Family: label-temporal (tiny 1D CNN on per-position normalized bytes).
Why: Anomalies (spike, level shift, frequency change) are local temporal patterns; a 1D convolution with kernel 3 captures them better than position-wise linear models. The model adds only ~700 bytes (8 filters, global average pooling, 2-class linear) and ~500 FLOPs/item.
Failure: If dev accuracy does not exceed label-linear by >0.5% (absolute), the extra complexity is not justified.
```

```python
"""label-temporal: tiny 1D CNN on per-position normalized bytes.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score (fixed from train) -> Conv1d(1->8, k=3, pad=1) -> ReLU -> GlobalAvgPool -> Linear(8->2).
Exported as float32: magic 0x54454D31, d, H, C; mean[d], std[d]; conv_w[H][3], conv_b[H]; lin_w[H][C], lin_b[C]."""
import json, math, struct, sys

import numpy as np

H = 8
KERNEL = 3
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
PAD = KERNEL // 2  # 1


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def im2col(x, kernel=3, pad=1):
    """x: (n, d) -> (n, d, kernel) with zero padding."""
    n, d = x.shape
    col = np.zeros((n, d, kernel), dtype=np.float32)
    for i in range(d):
        for k in range(kernel):
            idx = i + k - pad
            if 0 <= idx < d:
                col[:, i, k] = x[:, idx]
    return col


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_bytes.shape[1]
    assert d == 64

    rng = np.random.default_rng(SEED)

    # Per-position normalization on full training set
    X = X_bytes.astype(np.float64)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X_norm = (X - mean) / std  # (n, d) float64

    # Model parameters (float32)
    # Conv: (kernel, H) -> we store as (H, kernel) for infer convenience
    scale = math.sqrt(6.0 / kernel)
    conv_w = (rng.uniform(-1, 1, (kernel, H)) * scale).astype(np.float32)  # (3, H)
    conv_b = np.zeros(H, np.float32)
    # Linear: (H, C)
    lin_w = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X_norm.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_batch = X_norm[idx].astype(np.float32)  # (b, d)
            y_batch = y[idx]
            b = x_batch.shape[0]

            # Forward
            col = im2col(x_batch, KERNEL, PAD)  # (b, d, 3)
            z = col @ conv_w + conv_b  # (b, d, H)
            h = np.maximum(z, 0)
            p = h.mean(axis=1)  # (b, H)
            s_logits = p @ lin_w + lin_b  # (b, C)

            # Softmax cross-entropy gradient
            max_s = s_logits.max(axis=1, keepdims=True)
            exp_s = np.exp(s_logits - max_s)
            probs = exp_s / exp_s.sum(axis=1, keepdims=True)
            probs[np.arange(b), y_batch] -= 1.0
            grad_s = probs / b  # (b, C)

            # Backward linear
            grad_lin_w = p.T @ grad_s  # (H, C)
            grad_lin_b = grad_s.sum(axis=0)  # (C,)
            grad_p = grad_s @ lin_w.T  # (b, H)

            # Backward pool
            grad_h = grad_p[:, None, :] / d  # (b, 1, H) -> broadcast to (b, d, H)

            # Backward ReLU
            grad_z = grad_h * (z > 0)  # (b, d, H)

            # Backward conv
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for i in range(d):
                grad_conv_w += col[:, i, :].T @ grad_z[:, i, :]  # (3, H)
                grad_conv_b += grad_z[:, i, :].sum(axis=0)
            # L2 regularization
            grad_conv_w += L2 * conv_w
            grad_lin_w += L2 * lin_w

            grads = [grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]

            # Adam update
            t = 1  # we don't track global step perfectly but close enough; use epoch*iter? Simpler: increment per batch
            # We'll maintain a global step counter
            # Actually, we need a persistent t. Let's add a variable.
            # We'll restructure: move t outside loops.
            pass  # placeholder

    # Re-implement with proper Adam step counter
    # Let's rewrite the training loop with a global step.

    # Re-initialize for cleanliness
    conv_w = (rng.uniform(-1, 1, (kernel, H)) * scale).astype(np.float32)
    conv_b = np.zeros(H, np.float32)
    lin_w = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)
    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_batch = X_norm[idx].astype(np.float32)
            y_batch = y[idx]
            b = x_batch.shape[0]

            col = im2col(x_batch, KERNEL, PAD)
            z = col @ conv_w + conv_b
            h = np.maximum(z, 0)
            p = h.mean(axis=1)
            s_logits = p @ lin_w + lin_b

            max_s = s_logits.max(axis=1, keepdims=True)
            exp_s = np.exp(s_logits - max_s)
            probs = exp_s / exp_s.sum(axis=1, keepdims=True)
            probs[np.arange(b), y_batch] -= 1.0
            grad_s = probs / b

            grad_lin_w = p.T @ grad_s
            grad_lin_b = grad_s.sum(axis=0)
            grad_p = grad_s @ lin_w.T
            grad_h = grad_p[:, None, :] / d
            grad_z = grad_h * (z > 0)

            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for i in range(d):
                grad_conv_w += col[:, i, :].T @ grad_z[:, i, :]
                grad_conv_b += grad_z[:, i, :].sum(axis=0)
            grad_conv_w += L2 * conv_w
            grad_lin_w += L2 * lin_w

            grads = [grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, H, C; mean[d], std[d]; conv_w[H][3], conv_b[H]; lin_w[H][C], lin_b[C]
    # Note: conv_w stored as (H, 3) for infer (row-major per filter)
    conv_w_out = conv_w.T.astype(np.float32)  # (H, 3)
    mean32 = mean.astype(np.float32)
    std32 = std.astype(np.float32)
    out = struct.pack("<4i", 0x54454D31, d, H, C)
    out += mean32.tobytes() + std32.tobytes()
    out += conv_w_out.tobytes() + conv_b.astype(np.float32).tobytes()
    out += lin_w.astype(np.float32).tobytes() + lin_b.astype(np.float32).tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-temporal infer: ./infer weights.bin in.rec N
 * 1D CNN: per-position normalize -> Conv1d(1->8, k=3, pad=1) -> ReLU -> GlobalAvgPool -> Linear(8->2).
 * Weights format: magic 0x54454D31, int32 d,H,C; float32 mean[d], std[d]; conv_w[H][3], conv_b[H]; lin_w[H][C], lin_b[C]. */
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
    if (nw < 16 || hd[0] != 0x54454D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 64 || H != 8 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 16L + 4L * (2L * d + 3L * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std = mean + d;
    const float *conv_w = std + d;           // [H][3]
    const float *conv_b = conv_w + 3L * H;
    const float *lin_w = conv_b + H;         // [H][C]
    const float *lin_b = lin_w + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = calloc(H, sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize and compute conv + ReLU + accumulate for global avg pool
        for (int c = 0; c < H; c++) acc[c] = 0.0f;

        for (int j = 0; j < d; j++) {
            float center = (xi[j] - mean[j]) / std[j];
            float left = (j > 0) ? (xi[j - 1] - mean[j - 1]) / std[j - 1] : 0.0f;
            float right = (j < d - 1) ? (xi[j + 1] - mean[j + 1]) / std[j + 1] : 0.0f;

            for (int c = 0; c < H; c++) {
                const float *w = conv_w + c * 3;
                float val = left * w[0] + center * w[1] + right * w[2] + conv_b[c];
                if (val > 0.0f) acc[c] += val;
            }
        }

        for (int c = 0; c < H; c++) acc[c] /= (float)d;

        scores[0] = lin_b[0]; scores[1] = lin_b[1];
        for (int c = 0; c < H; c++) {
            scores[0] += acc[c] * lin_w[c * C + 0];
            scores[1] += acc[c] * lin_w[c * C + 1];
        }

        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```