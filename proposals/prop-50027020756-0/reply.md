```hypothesis
Family: label-tcn (tiny 1D CNN with global pooling). The anomalies (spike, level shift, frequency change) are local or global temporal patterns that a small convolutional front-end captures better than per-position linear weights. A 5-tap, 8-filter conv + ReLU + global average pooling + linear head has ~70 params, runs in ~2k cycles/item, and should beat linear accuracy on this signal-like task. Failure: dev accuracy ≤ label-linear baseline.
```

```python
"""label-tcn: Tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: dequantize -> Conv1d(8 filters, kernel=5, padding=2) -> ReLU ->
GlobalAvgPool -> Linear(2). Trained with Adam, deterministic seed 1.
Weights format (little-endian):
  uint32 magic=0x434E4E31 ('CNN1'), d=64, F=8, K=5, C=2
  float32 conv_w[F][K], conv_b[F], fc_w[F][C], fc_b[C]
"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, EPOCHS = 3e-3, 1e-4, 64, 60
F, K, C = 8, 5, 2  # filters, kernel, classes
D = 64             # input length (fixed by card)
PAD = K // 2       # 2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def dequant(x):
    # (x+4)/8*255 -> x = byte/255*8 - 4
    return (x.astype(np.float32) * (8.0/255.0) - 4.0)

def conv1d(x, w, b):
    # x: [N, D], w: [F, K], b: [F] -> [N, F, D]
    N, D = x.shape
    F, K = w.shape
    out = np.zeros((N, F, D), np.float32)
    xp = np.pad(x, ((0,0),(PAD,PAD)), mode='constant')
    for f in range(F):
        for k in range(K):
            out[:, f, :] += xp[:, k:k+D] * w[f, k]
        out[:, f, :] += b[f]
    return out

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == D
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N = X_bytes.shape[0]

    X = dequant(X_bytes)  # [N, D]

    rng = np.random.default_rng(SEED)
    # He init for ReLU
    conv_w = (rng.normal(0, math.sqrt(2.0/(K)), (F, K))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    fc_w = (rng.normal(0, math.sqrt(2.0/F), (F, C))).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            x, yy = X[idx], y[idx]
            # forward
            h = conv1d(x, conv_w, conv_b)          # [B, F, D]
            h = np.maximum(h, 0)                   # ReLU
            h_pool = h.mean(axis=2)                # [B, F]
            logits = h_pool @ fc_w + fc_b          # [B, C]
            # softmax + cross-entropy grad
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = (probs / len(yy)).astype(np.float32)  # [B, C]
            # grad fc
            grad_fc_w = h_pool.T @ grad_logits + L2 * fc_w
            grad_fc_b = grad_logits.sum(axis=0)
            # grad pool
            grad_pool = grad_logits @ fc_w.T         # [B, F]
            # grad ReLU
            grad_h = grad_pool[:, :, None] / D       # [B, F, D]
            grad_h[h <= 0] = 0
            # grad conv
            xp = np.pad(x[idx], ((0,0),(PAD,PAD)), mode='constant')
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(F):
                for k in range(K):
                    grad_conv_w[f, k] = (xp[:, k:k+D] * grad_h[:, f, :]).sum(axis=0) + L2 * conv_w[f, k]
                grad_conv_b[f] = grad_h[:, f, :].sum() + L2 * conv_b[f]
            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<5I", magic, D, F, K, C)
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-tcn infer: ./infer weights.bin in.rec N
 * Tiny 1D CNN: dequantize -> Conv1d(8,5,pad=2) -> ReLU -> GlobalAvgPool -> Linear(2) */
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
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int D = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (D != 64 || F != 8 || K != 5 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t exp = 20 + 4L*( (long)F*K + F + (long)F*C + C );
    if (nw != exp) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, exp); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *conv_w = p; p += F*K;
    const float *conv_b = p; p += F;
    const float *fc_w = p; p += F*C;
    const float *fc_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float h_pool[8], logits[2];
    const float SCALE = 8.0f/255.0f, BIAS = -4.0f;
    const int PAD = 2;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }

        // Dequantize into local buffer
        float xf[64];
        for (int j = 0; j < D; j++) xf[j] = xi[j] * SCALE + BIAS;

        // Conv1d + ReLU, accumulate pool sums
        for (int f = 0; f < F; f++) h_pool[f] = 0.0f;

        for (int t = 0; t < D; t++) {
            for (int f = 0; f < F; f++) {
                float acc = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - PAD;
                    float xv = (idx >= 0 && idx < D) ? xf[idx] : 0.0f;
                    acc += xv * conv_w[f*K + kk];
                }
                if (acc > 0.0f) h_pool[f] += acc;
            }
        }
        for (int f = 0; f < F; f++) h_pool[f] /= D;

        // FC
        for (int c = 0; c < C; c++) {
            float acc = fc_b[c];
            for (int f = 0; f < F; f++) acc += h_pool[f] * fc_w[f*C + c];
            logits[c] = acc;
        }

        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```