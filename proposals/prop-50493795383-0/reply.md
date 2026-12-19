```hypothesis
Family: label-cnn1d (tiny 1D CNN). The data are 64-sample quantized sinusoids where anomalies (spikes, level shifts, frequency changes) are local or global temporal patterns. A 1D convolution with small kernels detects spikes (high-frequency response), level-shift edges (step response), and frequency changes (period alteration) better than per-byte independent linear models. Global average pooling gives translation invariance for spike position. With ~50 parameters it should beat label-linear on accuracy while staying extremely fast at inference. If dev accuracy ≤ label-linear, the temporal inductive bias adds no value here.
```
```python
"""label-cnn1d: tiny 1D CNN for fixed-size byte sequences (anomaly windows).
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: input(64) -> Conv1d(1->8, k=3, pad=1) -> ReLU -> GlobalAvgPool -> Linear(8->2).
Exported as int32 magic 0x434E4E31, d=64, C=2; float32 W_conv[8][3], b_conv[8], W_fc[8][2], b_fc[2].
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, EPOCHS = 1e-2, 1e-4, 64, 50  # small net, fast convergence
C_OUT, K = 8, 3  # 8 filters, kernel 3
D = 64  # input length (fixed by task)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == D
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Normalize input to [-1, 1] roughly: (x - 127.5) / 127.5
    Xf = (X.astype(np.float32) - 127.5) / 127.5  # (n, 64)
    Xf = Xf[:, :, None]  # (n, 64, 1)

    # Init: He for conv, Xavier for fc
    W_conv = (rng.normal(0, math.sqrt(2.0 / K), (C_OUT, K)).astype(np.float32))  # (8, 3)
    b_conv = np.zeros(C_OUT, np.float32)
    W_fc = (rng.normal(0, math.sqrt(2.0 / C_OUT), (C_OUT, C)).astype(np.float32))  # (8, 2)
    b_fc = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def conv1d(x, W, b):  # x: (n, 64, 1), W: (8, 3), b: (8,) -> (n, 64, 8)
        n, L, _ = x.shape
        out = np.zeros((n, L, C_OUT), np.float32)
        # pad=1: indices -1..L map to 0..L-1 with zero pad
        for c in range(C_OUT):
            wc = W[c]
            bc = b[c]
            # vectorized: three shifts
            out[:, :, c] = bc
            out[:, 1:, c] += x[:, :-1, 0] * wc[0]  # left neighbor * w[0]
            out[:, :, c] += x[:, :, 0] * wc[1]      # center * w[1]
            out[:, :-1, c] += x[:, 1:, 0] * wc[2]   # right neighbor * w[2]
        return out

    def softmax_grad(logits, y):  # logits (n, C), y (n,)
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(y)), y] -= 1.0
        return probs / len(y)  # (n, C)

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = Xf[idx]  # (b, 64, 1)
            yb = y[idx]

            # Forward
            h = conv1d(xb, W_conv, b_conv)          # (b, 64, 8)
            h_relu = np.maximum(h, 0)
            pool = h_relu.mean(axis=1)              # (b, 8)
            logits = pool @ W_fc + b_fc             # (b, 2)

            # Backward
            g_logits = softmax_grad(logits, yb)     # (b, 2)
            g_pool = g_logits @ W_fc.T              # (b, 8)
            g_fc_W = pool.T @ g_logits + L2 * W_fc  # (8, 2)
            g_fc_b = g_logits.sum(axis=0)           # (2,)

            g_relu = g_pool[:, None, :] / 64.0      # (b, 1, 8) broadcast over time
            g_relu = g_relu * (h > 0)               # ReLU grad

            # Conv grads: W_conv (8, 3), b_conv (8,)
            g_conv_W = np.zeros_like(W_conv)
            g_conv_b = np.zeros_like(b_conv)
            # For each filter c:
            # g_conv_b[c] = sum_{b,t} g_relu[b, t, c]
            # g_conv_W[c, 0] = sum_{b,t} g_relu[b, t, c] * x[b, t-1]
            # g_conv_W[c, 1] = sum_{b,t} g_relu[b, t, c] * x[b, t]
            # g_conv_W[c, 2] = sum_{b,t} g_relu[b, t, c] * x[b, t+1]
            xb_sq = xb[:, :, 0]  # (b, 64)
            for c in range(C_OUT):
                g = g_relu[:, :, c]  # (b, 64)
                g_conv_b[c] = g.sum()
                g_conv_W[c, 0] = (g[:, 1:] * xb_sq[:, :-1]).sum()
                g_conv_W[c, 1] = (g * xb_sq).sum()
                g_conv_W[c, 2] = (g[:, :-1] * xb_sq[:, 1:]).sum()
            g_conv_W += L2 * W_conv

            grads = [g_conv_W, g_conv_b, g_fc_W, g_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights: magic, d, C; then W_conv[8][3], b_conv[8], W_fc[8][2], b_fc[2]
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<3i", magic, D, C)
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_fc.astype("<f4").tobytes()
    out += b_fc.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0/1).
 * Weights: magic 0x434E4E31, d=64, C=2; float32 W_conv[8][3], b_conv[8], W_fc[8][2], b_fc[2]. */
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
    if (nw < 12 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (d != 64 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    const int COUT = 8, K = 3;
    long expected = 12 + 4L * (COUT * K + COUT + COUT * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 3);
    const float *W_conv = p; p += COUT * K;
    const float *b_conv = p; p += COUT;
    const float *W_fc = p; p += COUT * C;
    const float *b_fc = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float h[64][8];      // conv output before ReLU
    float pool[8];       // global avg pool
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize to [-1,1] and conv1d with pad=1
        for (int t = 0; t < d; t++) {
            float xt = (xi[t] - 127.5f) / 127.5f;
            float xl = (t > 0) ? (xi[t-1] - 127.5f) / 127.5f : 0.0f;
            float xr = (t < d-1) ? (xi[t+1] - 127.5f) / 127.5f : 0.0f;
            for (int c = 0; c < COUT; c++) {
                const float *wc = W_conv + c * K;
                h[t][c] = b_conv[c] + xl * wc[0] + xt * wc[1] + xr * wc[2];
            }
        }
        // ReLU + global average pool
        for (int c = 0; c < COUT; c++) {
            float sum = 0.0f;
            for (int t = 0; t < d; t++) {
                float v = h[t][c];
                sum += (v > 0.0f) ? v : 0.0f;
            }
            pool[c] = sum / d;
        }
        // FC
        logits[0] = b_fc[0]; logits[1] = b_fc[1];
        for (int c = 0; c < COUT; c++) {
            logits[0] += pool[c] * W_fc[c * 2 + 0];
            logits[1] += pool[c] * W_fc[c * 2 + 1];
        }
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```