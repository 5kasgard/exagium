```hypothesis
Family: label-cnn1d (1D convolutional net with 8 filters, kernel 3, global average pooling, linear head).
Why: Anomalies are temporal patterns (spike, level shift, frequency change) that a small CNN can capture better than per-byte linear features, while adding only ~2k FLOPs/item.
Failure: If dev accuracy does not beat label-linear by ≥0.5% (absolute), the extra complexity is not justified.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: per-byte z-score -> Conv1d(1->8, k=3, pad=1) -> ReLU -> GlobalAvgPool -> Linear(8->2).
Exported weights: magic 0x434E4E31, d, num_filters, kernel_size, C; float32 mean[d], std[d], conv_w[F][K], conv_b[F], fc_w[F][C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
NUM_FILTERS = 8
KERNEL_SIZE = 3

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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]

    # per-byte normalization
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = ((X.astype(np.float32) - mu) / sd).astype(np.float32)  # (n, d)

    rng = np.random.default_rng(SEED)
    # He init for conv (input channels=1)
    conv_w = rng.normal(0, math.sqrt(2.0 / KERNEL_SIZE), (NUM_FILTERS, KERNEL_SIZE)).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, np.float32)
    # He init for fc (input features = NUM_FILTERS)
    fc_w = rng.normal(0, math.sqrt(2.0 / NUM_FILTERS), (NUM_FILTERS, C)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]          # (B, d)
            yy = y[idx]          # (B,)
            B = x.shape[0]

            # ---- forward ----
            # conv with padding=1 -> (B, d, NUM_FILTERS)
            # we compute per filter, per position
            conv_out = np.zeros((B, d, NUM_FILTERS), np.float32)
            for f in range(NUM_FILTERS):
                w = conv_w[f]   # (K,)
                b = conv_b[f]
                for k in range(KERNEL_SIZE):
                    pos = k - 1  # -1, 0, 1
                    if pos == -1:
                        # left padding: zero
                        pass
                    elif pos == 0:
                        conv_out[:, :, f] += x * w[k]
                    else:  # pos == 1
                        conv_out[:, 1:, f] += x[:, :-1] * w[k]
                conv_out[:, :, f] += b
            # ReLU
            np.maximum(conv_out, 0, out=conv_out)
            # global average pool -> (B, NUM_FILTERS)
            pooled = conv_out.mean(axis=1)
            # fc -> logits (B, C)
            logits = pooled @ fc_w + fc_b

            # softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits, dtype=np.float32)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = probs / B  # (B, C)

            # ---- backward ----
            # fc gradients
            grad_fc_w = pooled.T @ grad_logits + L2 * fc_w   # (F, C)
            grad_fc_b = grad_logits.sum(axis=0)              # (C,)
            # pooled gradients
            grad_pooled = grad_logits @ fc_w.T               # (B, F)
            # conv_out gradients (after ReLU)
            grad_conv_out = grad_pooled[:, None, :] / d      # (B, 1, F) broadcast to (B, d, F)
            grad_conv_out[conv_out == 0] = 0.0

            # conv_w, conv_b gradients
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(NUM_FILTERS):
                g = grad_conv_out[:, :, f]   # (B, d)
                grad_conv_b[f] = g.sum()
                for k in range(KERNEL_SIZE):
                    pos = k - 1
                    if pos == -1:
                        continue
                    elif pos == 0:
                        grad_conv_w[f, k] = (g * x).sum()
                    else:
                        grad_conv_w[f, k] = (g[:, 1:] * x[:, :-1]).sum()
                grad_conv_w[f] += L2 * conv_w[f]

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # ---- export ----
    # magic, d, NUM_FILTERS, KERNEL_SIZE, C
    header = struct.pack("<5i", 0x434E4E31, d, NUM_FILTERS, KERNEL_SIZE, C)
    body = (mu.tobytes() + sd.tobytes() +
            conv_w.tobytes() + conv_b.tobytes() +
            fc_w.tobytes() + fc_b.tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class index (0/1).
 * Weights format: magic 0x434E4E31, int32 d, F, K, C; float32 mean[d], std[d], conv_w[F][K], conv_b[F], fc_w[F][C], fc_b[C]. */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 3 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 20L + (long)d * 4 * 2 + (long)F * K * 4 + (long)F * 4 + (long)F * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(d * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // conv + ReLU + accumulate for global average pooling
        for (int f = 0; f < F; f++) pooled[f] = 0.0f;
        for (int p = 0; p < d; p++) {
            for (int f = 0; f < F; f++) {
                float val = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = p + kk - 1;
                    if (idx >= 0 && idx < d) {
                        val += norm[idx] * conv_w[(long)f * K + kk];
                    }
                }
                if (val < 0.0f) val = 0.0f;
                pooled[f] += val;
            }
        }
        for (int f = 0; f < F; f++) pooled[f] /= d;

        // fully connected
        for (int c = 0; c < C; c++) {
            float s = fc_b[c];
            for (int f = 0; f < F; f++) s += pooled[f] * fc_w[(long)f * C + c];
            scores[c] = s;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```