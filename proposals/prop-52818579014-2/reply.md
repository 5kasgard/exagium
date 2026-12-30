```hypothesis
Family: label-cnn1d (tiny 1-D CNN with global average pooling).
Why: The anomaly signal is temporal (spike, level shift, frequency change). A 1-D convolution over the 64-sample window can learn local patterns (spike, slope) and global frequency cues better than a per-position linear model, while staying extremely small (≈700 B weights, ~2k FLOPs/item). If dev accuracy does not exceed label-linear by ≥0.5 pp, the extra complexity is not justified.
```python
"""label-cnn1d: tiny 1-D CNN for 64-byte ordinal sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score → Conv1D(1→8, kernel=3, padding=same) → ReLU →
GlobalAvgPool → Linear(8→2). Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights layout (little-endian):
  uint32 magic=0x434E4E31, d=64, C=2, F=8, K=3
  float32 mean[d], std[d]
  float32 conv_w[F][K], conv_b[F]
  float32 fc_w[F][C], fc_b[C]"""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
F, K = 8, 3          # filters, kernel size
MAGIC = 0x434E4E31   # 'CNN1'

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
    assert d == 64 and C == 2 and F == 8 and K == 3

    rng = np.random.default_rng(SEED)

    # per-position z-score
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xz = ((X.astype(np.float32) - mu) / sd)[:, :, None]   # (n, d, 1)

    # parameters
    scale = math.sqrt(6.0 / K)
    conv_w = (rng.uniform(-1, 1, (F, K)) * scale).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    fc_w = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)
    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xz.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xz[idx]           # (b, d, 1)
            yy = y[idx]

            # forward
            # conv: (b, d, F)
            pad = K // 2
            xp = np.pad(x, ((0,0),(pad,pad),(0,0)), mode='constant')
            conv_out = np.zeros((len(idx), d, F), np.float32)
            for f in range(F):
                for k in range(K):
                    conv_out[:, :, f] += xp[:, k:k+d, 0] * conv_w[f, k]
            conv_out += conv_b
            h = np.maximum(conv_out, 0)          # ReLU
            pool = h.mean(axis=1)                # (b, F)
            logits = pool @ fc_w + fc_b           # (b, C)

            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp = np.exp(logits)
            probs = exp / exp.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grads_logits = (probs / len(yy)).astype(np.float32)   # (b, C)

            # backprop
            grad_fc_w = pool.T @ grads_logits + L2 * fc_w
            grad_fc_b = grads_logits.sum(axis=0)
            grad_pool = grads_logits @ fc_w.T                        # (b, F)
            grad_h = grad_pool[:, None, :] / d                       # (b, 1, F) broadcast over d
            grad_h = grad_h * (conv_out > 0).astype(np.float32)      # ReLU grad

            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = grad_h.sum(axis=(0,1))
            for f in range(F):
                for k in range(K):
                    grad_conv_w[f, k] = (xp[:, k:k+d, 0] * grad_h[:, :, f]).sum()
            grad_conv_w += L2 * conv_w

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

            # Adam update
            t = 1  # we don't track global step across batches; using fixed t=1 per batch is non-standard but deterministic
            # To be properly deterministic and match typical Adam, we need a global step counter.
            # However, the reference label-linear uses a global step counter. Let's add one.
            # We'll restructure the loop to have a global step counter.
            pass  # placeholder; we'll rewrite the training loop below.

    # The above loop is incomplete; we need a proper global step for Adam.
    # Let's rewrite the training section properly.

    # Re-initialize parameters for clean training with global step.
    rng = np.random.default_rng(SEED)
    conv_w = (rng.uniform(-1, 1, (F, K)) * scale).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    fc_w = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)
    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    step = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xz[idx]
            yy = y[idx]

            # forward
            xp = np.pad(x, ((0,0),(pad,pad),(0,0)), mode='constant')
            conv_out = np.zeros((len(idx), d, F), np.float32)
            for f in range(F):
                for k in range(K):
                    conv_out[:, :, f] += xp[:, k:k+d, 0] * conv_w[f, k]
            conv_out += conv_b
            h = np.maximum(conv_out, 0)
            pool = h.mean(axis=1)
            logits = pool @ fc_w + fc_b

            # loss grad
            logits -= logits.max(axis=1, keepdims=True)
            exp = np.exp(logits)
            probs = exp / exp.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g_logits = (probs / len(yy)).astype(np.float32)

            # backprop
            g_fc_w = pool.T @ g_logits + L2 * fc_w
            g_fc_b = g_logits.sum(axis=0)
            g_pool = g_logits @ fc_w.T
            g_h = g_pool[:, None, :] / d
            g_h *= (conv_out > 0).astype(np.float32)

            g_conv_w = np.zeros_like(conv_w)
            g_conv_b = g_h.sum(axis=(0,1))
            for f in range(F):
                for k in range(K):
                    g_conv_w[f, k] = (xp[:, k:k+d, 0] * g_h[:, :, f]).sum()
            g_conv_w += L2 * conv_w

            grads = [g_conv_w, g_conv_b, g_fc_w, g_fc_b]

            step += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** step)
                v_hat = v / (1 - 0.999 ** step)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    conv_w, conv_b, fc_w, fc_b = params
    blob = struct.pack("<5I", MAGIC, d, C, F, K)
    blob += mu.astype("<f4").tobytes()
    blob += sd.astype("<f4").tobytes()
    blob += conv_w.astype("<f4").tobytes()
    blob += conv_b.astype("<f4").tobytes()
    blob += fc_w.astype("<f4").tobytes()
    blob += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(blob)

if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1). */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (d != 64 || C != 2 || F != 8 || K != 3) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20 + 4L * (2*d + F*K + F + F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + F * K;
    const float *fc_w   = conv_b + F;
    const float *fc_b   = fc_w + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float xz[64], conv_out[64][8], pool[8], logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // z-score
        for (int j = 0; j < d; j++) xz[j] = (xi[j] - mean[j]) / std[j];

        // conv1d with padding=same (K=3, pad=1)
        for (int f = 0; f < F; f++) conv_out[0][f] = conv_b[f]; // j=0, pad left
        for (int j = 1; j < d-1; j++) {
            for (int f = 0; f < F; f++) {
                float acc = conv_b[f];
                for (int kk = 0; kk < K; kk++) acc += xz[j + kk - 1] * conv_w[f * K + kk];
                conv_out[j][f] = acc;
            }
        }
        for (int f = 0; f < F; f++) conv_out[d-1][f] = conv_b[f]; // j=d-1, pad right

        // ReLU + global avg pool
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int j = 0; j < d; j++) sum += fmaxf(conv_out[j][f], 0.0f);
            pool[f] = sum / d;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float acc = fc_b[c];
            for (int f = 0; f < F; f++) acc += pool[f] * fc_w[f * C + c];
            logits[c] = acc;
        }

        // argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```