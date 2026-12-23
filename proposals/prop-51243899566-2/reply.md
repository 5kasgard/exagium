```hypothesis
Family: label-cnn1d (1D CNN with global max pooling).  
Why: Anomalies are local temporal patterns (spike, level shift, frequency change) in 64-step sequences. A small 1D convolution (8 filters, kernel 5) with ReLU and global max pooling captures shift-invariant features, then a tiny linear head classifies. This adds only ~66 params vs. label-linear's 64*256*2 table, so inference stays fast.  
Failure sign: Dev accuracy <= label-linear or instructions/item > 2x label-linear.
```

```python
"""label-cnn1d: 1D CNN (8 filters, kernel 5, ReLU, global max pool, linear) for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Weight format (little-endian):
  int32 magic=0x434E4E31, d=64, H=8, C=2, K=5
  float32 mean[d], std[d]
  float32 conv_w[H*K], conv_b[H]
  float32 fc_w[H*C], fc_b[C]"""
import json, math, struct, sys
import numpy as np

H, K, C = 8, 5, 2
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 600000, 80
PAD = K // 2
MAGIC = 0x434E4E31  # 'CNN1'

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
    assert d == 64 and card["classes"] == 2

    rng = np.random.default_rng(SEED)
    # per-position z-score
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Xn = ((X - mean) / std).astype(np.float32)  # (n, 64)

    # init weights
    conv_w = (rng.uniform(-1, 1, (H, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    conv_b = np.zeros(H, np.float32)
    fc_w = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)
    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(x):
        # x: (B, 64)
        B = x.shape[0]
        # conv: (B, 64, H)
        conv_out = np.zeros((B, d, H), np.float32)
        for h in range(H):
            for k in range(K):
                pos = k - PAD
                if 0 <= pos < d:
                    conv_out[:, pos, h] += x[:, pos] * conv_w[h, k]
        conv_out += conv_b
        np.maximum(conv_out, 0, out=conv_out)  # ReLU
        # global max pool over time
        pooled = conv_out.max(axis=1)  # (B, H)
        # linear
        logits = pooled @ fc_w + fc_b
        return logits, pooled, conv_out

    def backward(pooled, conv_out, g_logits, x):
        B = x.shape[0]
        # fc gradients
        g_fc_w = pooled.T @ g_logits + L2 * fc_w
        g_fc_b = g_logits.sum(axis=0)
        # pooled gradients
        g_pooled = g_logits @ fc_w.T  # (B, H)
        # max pool gradient: route to max positions
        g_conv_out = np.zeros_like(conv_out)
        for b in range(B):
            for h in range(H):
                max_pos = np.argmax(conv_out[b, :, h])
                g_conv_out[b, max_pos, h] = g_pooled[b, h]
        # ReLU gradient
        g_conv_out[conv_out <= 0] = 0.0
        # conv gradients
        g_conv_w = np.zeros_like(conv_w)
        g_conv_b = g_conv_out.sum(axis=(0, 1))
        for h in range(H):
            for k in range(K):
                pos = k - PAD
                if 0 <= pos < d:
                    g_conv_w[h, k] = (x[:, pos] * g_conv_out[:, pos, h]).sum() + L2 * conv_w[h, k]
        # input gradient not needed
        return g_conv_w, g_conv_b, g_fc_w, g_fc_b

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = Xn[idx], y[idx]
            logits, pooled, conv_out = forward(xb)
            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            g_logits = probs / len(yb)
            grads = backward(pooled, conv_out, g_logits, xb)
            t += 1
            for p, gr in zip(params, grads):
                m, v = state[params.index(p)]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # write weights
    out = struct.pack("<5i", MAGIC, d, H, C, K)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * 1D CNN: 8 filters, kernel 5, ReLU, global max pool, linear -> 2 classes.
 * Weight layout (see train.py). */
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
    int d = hd[1], H = hd[2], C = hd[3], K = hd[4];
    if (d != 64 || H != 8 || C != 2 || K != 5) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int PAD = K / 2;
    size_t expected = 20 + (size_t)(d + d + H * K + H + H * C + C) * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + H * K;
    const float *fc_w = conv_b + H;
    const float *fc_b = fc_w + H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float xn[64];
    float conv_out[64];  // reused per filter
    float pooled[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mean[j]) / std[j];
        // conv + ReLU + global max pool per filter
        for (int h = 0; h < H; h++) {
            float maxv = -INFINITY;
            for (int j = 0; j < d; j++) {
                float sum = conv_b[h];
                for (int kk = 0; kk < K; kk++) {
                    int p = j + kk - PAD;
                    if (p >= 0 && p < d) sum += xn[p] * conv_w[h * K + kk];
                }
                if (sum > maxv) maxv = sum;
            }
            pooled[h] = maxv > 0 ? maxv : 0.0f;  // ReLU after pooling (same as pooling ReLU'd outputs)
        }
        // linear
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int h = 0; h < H; h++) sum += pooled[h] * fc_w[h * C + c];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```