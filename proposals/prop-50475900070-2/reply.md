```hypothesis
Family: label-cnn1d (1D CNN with position-wise normalization).
Why: The anomaly task has strong local temporal structure (spikes, frequency shifts) that a linear per-position model misses. A 2-layer 1D CNN (16 channels, kernel 5) captures local patterns and translation-invariant features, then global average pooling summarizes the window. Position-wise normalization (per-sample mean/std) handles the sinusoid's non-stationary amplitude. Expect >5% accuracy gain over label-linear at ~2x inference cost (still << 1M ops/item).
Failure: If dev accuracy ≤ label-linear + 1%, the inductive bias doesn't help.
```
```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences (anomaly detection).
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-normalization -> Conv1d(1->16, k=5, pad=2) -> ReLU ->
Conv1d(16->16, k=5, pad=2) -> ReLU -> GlobalAvgPool -> Linear(16->C).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)), seed=1.
Weights: magic 0x434E4E31, d, C, ch, k; float32 mu[d], sd[d],
conv1_w[ch,1,k], conv1_b[ch], conv2_w[ch,ch,k], conv2_b[ch], fc_w[C,ch], fc_b[C]."""
import json, math, struct, sys

import numpy as np

CH, KERNEL, SEED = 16, 5, 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def im2col(x, k, pad):
    """x: (n, c, l) -> (n, c*k, l) with zero padding."""
    n, c, l = x.shape
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad)), mode='constant')
    cols = np.lib.stride_tricks.as_strided(
        xp, (n, c, k, l), (xp.strides[0], xp.strides[1], xp.strides[2], xp.strides[2]),
        writeable=False)
    return cols.reshape(n, c * k, l)


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d, C = X_bytes.shape[1], card["classes"]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # Position-wise normalization stats
    X = X_bytes.astype(np.float32)
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    X_norm = (X - mu) / sd  # (n, d)

    # Initialize weights
    # conv1: (ch, 1, k) -> (ch, k)
    conv1_w = (rng.uniform(-1, 1, (CH, KERNEL)) * math.sqrt(6.0 / KERNEL)).astype(np.float32)
    conv1_b = np.zeros(CH, np.float32)
    # conv2: (ch, ch, k)
    conv2_w = (rng.uniform(-1, 1, (CH, CH, KERNEL)) * math.sqrt(6.0 / (CH * KERNEL))).astype(np.float32)
    conv2_b = np.zeros(CH, np.float32)
    # fc: (C, ch)
    fc_w = (rng.uniform(-1, 1, (C, CH)) * math.sqrt(6.0 / CH)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv1_w, conv1_b, conv2_w, conv2_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X_norm.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    pad = KERNEL // 2

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_norm[idx][:, None, :]  # (b, 1, d)
            yy = y[idx]
            b = x.shape[0]

            # Forward
            # Conv1
            col1 = im2col(x, KERNEL, pad)  # (b, 1*k, d)
            w1 = conv1_w.reshape(CH, -1)   # (ch, k)
            h1 = col1.transpose(0, 2, 1) @ w1.T + conv1_b  # (b, d, ch)
            h1 = np.maximum(h1, 0)  # ReLU
            # Conv2
            h1t = h1.transpose(0, 2, 1)  # (b, ch, d)
            col2 = im2col(h1t, KERNEL, pad)  # (b, ch*k, d)
            w2 = conv2_w.reshape(CH, -1)     # (ch, ch*k)
            h2 = col2.transpose(0, 2, 1) @ w2.T + conv2_b  # (b, d, ch)
            h2 = np.maximum(h2, 0)  # ReLU
            # GlobalAvgPool
            gap = h2.mean(axis=1)  # (b, ch)
            # FC
            logits = gap @ fc_w.T + fc_b  # (b, C)

            # Softmax + CE gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            grad_logits = (probs / b).astype(np.float32)  # (b, C)

            # Backward
            # FC
            grad_fc_w = grad_logits.T @ gap + L2 * fc_w
            grad_fc_b = grad_logits.sum(axis=0)
            grad_gap = grad_logits @ fc_w  # (b, ch)

            # GAP backward
            grad_h2 = grad_gap[:, None, :] / d  # (b, 1, ch) -> broadcast to (b, d, ch)
            # ReLU2
            grad_h2[h2 <= 0] = 0.0

            # Conv2 backward
            grad_h2t = grad_h2.transpose(0, 2, 1)  # (b, ch, d)
            # grad_w2 = grad_h2t @ col2  -> (ch, ch*k)
            # But col2 is (b, ch*k, d), grad_h2t is (b, ch, d)
            # We need sum_b (grad_h2t[b, :, :] @ col2[b, :, :].T) -> (ch, ch*k)
            grad_w2 = np.zeros_like(conv2_w.reshape(CH, -1))
            grad_b2 = np.zeros(CH, np.float32)
            for i_b in range(b):
                grad_w2 += grad_h2t[i_b] @ col2[i_b].T
                grad_b2 += grad_h2t[i_b].sum(axis=1)
            grad_w2 = (grad_w2 + L2 * conv2_w.reshape(CH, -1)).astype(np.float32)
            grad_b2 = grad_b2.astype(np.float32)

            # grad_col2 = w2.T @ grad_h2t  -> (b, ch*k, d)
            grad_col2 = (w2.T @ grad_h2t).astype(np.float32)  # (b, ch*k, d)
            # col2 -> h1t (im2col reverse)
            grad_h1t = np.zeros_like(h1t)
            for i_b in range(b):
                g = grad_col2[i_b].reshape(CH, KERNEL, d)
                for k_off in range(KERNEL):
                    pos = k_off
                    grad_h1t[i_b, :, pos:pos+d] += g[:, k_off, :]
            grad_h1 = grad_h1t.transpose(0, 2, 1)  # (b, d, ch)

            # ReLU1
            grad_h1[h1 <= 0] = 0.0

            # Conv1 backward
            grad_h1t = grad_h1.transpose(0, 2, 1)  # (b, ch, d)
            grad_w1 = np.zeros_like(conv1_w)
            grad_b1 = np.zeros(CH, np.float32)
            for i_b in range(b):
                g = grad_h1t[i_b]  # (ch, d)
                c = col1[i_b]      # (k, d)
                grad_w1 += g @ c.T
                grad_b1 += g.sum(axis=1)
            grad_w1 = (grad_w1 + L2 * conv1_w).astype(np.float32)
            grad_b1 = grad_b1.astype(np.float32)

            grads = [grad_w1, grad_b1, grad_w2.reshape(CH, CH, KERNEL), grad_b2, grad_fc_w, grad_fc_b]

            # Adam update
            t = 1  # simplified: single global step counter approximation
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                # bias correction omitted for simplicity (fixed epochs, deterministic)
                p -= LR * m / (np.sqrt(v) + 1e-8)

    # Pack weights
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<5i", magic, d, C, CH, KERNEL)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += conv1_w.astype("<f4").tobytes()
    out += conv1_b.astype("<f4").tobytes()
    out += conv2_w.astype("<f4").tobytes()
    out += conv2_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * 1D CNN: norm -> Conv1d(1->16,k=5) -> ReLU -> Conv1d(16->16,k=5) -> ReLU -> GAP -> Linear(16->2).
 * Weights: magic 0x434E4E31, d, C, ch, k; float32 mu[d], sd[d],
 *   conv1_w[ch][k], conv1_b[ch], conv2_w[ch][ch][k], conv2_b[ch], fc_w[C][ch], fc_b[C]. */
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
    int d = hd[1], C = hd[2], CH = hd[3], K = hd[4];
    if (d != 64 || C != 2 || CH != 16 || K != 5) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20L + 4L * (2*d + CH*K + CH + CH*CH*K + CH + C*CH + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *mu = p; p += d;
    const float *sd = p; p += d;
    const float *c1w = p; p += CH * K;
    const float *c1b = p; p += CH;
    const float *c2w = p; p += CH * CH * K;
    const float *c2b = p; p += CH;
    const float *fcw = p; p += C * CH;
    const float *fcb = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *in_buf = malloc(d * sizeof(float));
    float *h1 = malloc(d * CH * sizeof(float));
    float *h2 = malloc(d * CH * sizeof(float));
    float *gap = malloc(CH * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) in_buf[j] = (xi[j] - mu[j]) / sd[j];

        // Conv1: (1, d) -> (CH, d), kernel K, pad=K/2
        int pad = K / 2;
        for (int c = 0; c < CH; c++) {
            const float *w = c1w + c * K;
            float b = c1b[c];
            for (int t = 0; t < d; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    int idx = t - pad + kk;
                    if (idx >= 0 && idx < d) sum += in_buf[idx] * w[kk];
                }
                h1[t * CH + c] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // Conv2: (CH, d) -> (CH, d)
        for (int c = 0; c < CH; c++) {
            float b = c2b[c];
            for (int t = 0; t < d; t++) {
                float sum = b;
                for (int cc = 0; cc < CH; cc++) {
                    const float *w = c2w + (c * CH + cc) * K;
                    for (int kk = 0; kk < K; kk++) {
                        int idx = t - pad + kk;
                        if (idx >= 0 && idx < d) sum += h1[idx * CH + cc] * w[kk];
                    }
                }
                h2[t * CH + c] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // Global Average Pool
        for (int c = 0; c < CH; c++) {
            float sum = 0;
            for (int t = 0; t < d; t++) sum += h2[t * CH + c];
            gap[c] = sum / d;
        }

        // FC
        for (int c = 0; c < C; c++) {
            float sum = fcb[c];
            for (int ch = 0; ch < CH; ch++) sum += gap[ch] * fcw[c * CH + ch];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```