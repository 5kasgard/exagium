```hypothesis
Family: label-cnn1d — a tiny 1D CNN (8 filters, kernel 5, global max-pool, linear head) on per-position z-scored bytes.
Why: anomalies are local temporal patterns (spikes, level shifts, frequency changes) that convolution detects better than per-position linear models.
Failure signal: dev accuracy ≤ label-linear (≈0.90) or instructions/item ≥ 2× label-linear.
```
```python
"""label-cnn1d: tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score → Conv1d(1→8, k=5, pad=2) → ReLU → GlobalMaxPool → Linear(8→2).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)), seed=1, deterministic.
Weights layout (little-endian):
  magic=0x434E4E31 (int32), d=64 (int32), C=2 (int32), F=8 (int32), K=5 (int32)
  mean[d] (float32), std[d] (float32)
  conv_w[F][K] (float32), conv_b[F] (float32)
  fc_w[F][C] (float32), fc_b[C] (float32)
"""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
F, K = 8, 5  # filters, kernel size
PAD = K // 2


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
    assert d == 64
    C = card["classes"]
    assert C == 2

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # per-position z-score
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = ((X.astype(np.float32) - mu) / sd)[:, :, None]  # (n, d, 1)

    # init conv
    conv_w = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    # init fc
    fc_w = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(x):  # x: (B, d, 1)
        B = x.shape[0]
        # conv1d: (B, d, 1) * (F, K) -> (B, d, F)
        # manual valid conv with padding
        xpad = np.pad(x, ((0, 0), (PAD, PAD), (0, 0)), mode='constant')
        h = np.zeros((B, d, F), np.float32)
        for f in range(F):
            for k in range(K):
                h[:, :, f] += xpad[:, k:k+d, 0] * conv_w[f, k]
            h[:, :, f] += conv_b[f]
        h = np.maximum(h, 0)  # ReLU
        # global max pool over time
        h = h.max(axis=1)  # (B, F)
        # fc
        logits = h @ fc_w + fc_b  # (B, C)
        return logits, h

    def backward(h, grad_logits, x):  # h: (B,F), grad_logits: (B,C), x: (B,d,1)
        B = x.shape[0]
        # fc grads
        grad_fc_w = h.T @ grad_logits  # (F,C)
        grad_fc_b = grad_logits.sum(axis=0)  # (C,)
        grad_h = grad_logits @ fc_w.T  # (B,F)
        # ReLU grad
        grad_h_pre = grad_h * (h > 0)  # (B,F)
        # conv grads
        xpad = np.pad(x, ((0, 0), (PAD, PAD), (0, 0)), mode='constant')
        grad_conv_w = np.zeros_like(conv_w)
        grad_conv_b = np.zeros_like(conv_b)
        for f in range(F):
            for k in range(K):
                grad_conv_w[f, k] = (xpad[:, k:k+d, 0] * grad_h_pre[:, f]).sum()
            grad_conv_b[f] = grad_h_pre[:, f].sum()
        return [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = Xn[idx], y[idx]
            logits, h = forward(xb)
            # softmax + cross-entropy grad
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            grad_logits = probs / len(yb)
            grads = backward(h, grad_logits, xb)
            # L2
            grads[0] += L2 * conv_w
            grads[2] += L2 * fc_w
            # Adam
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
    out = struct.pack("<5i", magic, d, C, F, K)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
 * Input: d=64 bytes per record. Output: 1 byte class (0 or 1).
 * Weights: magic, d, C, F, K, mean[d], std[d], conv_w[F][K], conv_b[F], fc_w[F][C], fc_b[C] (all float32 LE). */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (d != 64 || C != 2 || F != 8 || K != 5) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int PAD = K / 2;
    size_t expected = 20 + (size_t)d * 2 * 4 + (size_t)F * K * 4 + (size_t)F * 4 + (size_t)F * C * 4 + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (size_t)F * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + (size_t)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float xn[64];
    float h_conv[64][8];
    float h_pool[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            xn[j] = (xi[j] - mean[j]) / std[j];
        }

        // conv1d + ReLU
        for (int f = 0; f < F; f++) {
            for (int j = 0; j < d; j++) {
                float acc = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - PAD;
                    float val = (idx >= 0 && idx < d) ? xn[idx] : 0.0f;
                    acc += val * conv_w[f * K + kk];
                }
                h_conv[j][f] = acc > 0.0f ? acc : 0.0f;
            }
        }

        // global max pool
        for (int f = 0; f < F; f++) {
            float m = h_conv[0][f];
            for (int j = 1; j < d; j++) if (h_conv[j][f] > m) m = h_conv[j][f];
            h_pool[f] = m;
        }

        // fc
        for (int c = 0; c < C; c++) {
            float acc = fc_b[c];
            for (int f = 0; f < F; f++) acc += h_pool[f] * fc_w[f * C + c];
            logits[c] = acc;
        }

        // argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```