```hypothesis
Family: label-cnn1d (1D convolution + global max pooling + linear).  
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes). Convolutional filters detect these with translation invariance; global max pooling selects the strongest response. This should beat per-position linear models at similar compute.  
Failure signal: Dev accuracy ≤ label-linear, or inference cost per item significantly higher.
```

```python
"""label-cnn1d: 1D CNN with global max pooling for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: per-position z-score -> conv1d (K filters, kernel=3, ReLU) -> global max pool -> linear (2 classes).
Exported weights: magic 0x434E4E31, d, K, C; float32 mean[d], std[d], conv_w[K][3], conv_b[K], fc_w[K][C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
K = 16            # number of filters
KERNEL = 3        # fixed kernel size
LR = 1e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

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
    C = card["classes"]
    assert d == 64 and C == 2 and all(t == "ordinal" for t in card["input"]["types"])

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Per-position normalization (float64 for stability, then cast)
    mean = X.mean(axis=0).astype(np.float64)
    std = X.std(axis=0).astype(np.float64)
    std[std == 0] = 1.0
    Xn = ((X - mean) / std).astype(np.float32)   # (n, d)

    rng = np.random.default_rng(SEED)

    # He init for conv (fan_in=3), Xavier for fc
    scale_conv = math.sqrt(2.0 / KERNEL)
    conv_w = (rng.normal(0, scale_conv, (K, KERNEL))).astype(np.float32)
    conv_b = np.zeros(K, np.float32)
    scale_fc = math.sqrt(6.0 / (K + C))
    fc_w = (rng.uniform(-scale_fc, scale_fc, (K, C))).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]          # (b, d)
            yy = y[idx]          # (b,)
            b = x.shape[0]

            # ---- forward ----
            # im2col: (b, d-KERNEL+1, KERNEL) -> (b*L, KERNEL) where L = d-KERNEL+1 = 62
            L = d - KERNEL + 1
            col = np.lib.stride_tricks.sliding_window_view(x, KERNEL, axis=1).reshape(b * L, KERNEL)
            conv_out = col @ conv_w.T + conv_b          # (b*L, K)
            conv_out = np.maximum(conv_out, 0)          # ReLU
            conv_out = conv_out.reshape(b, L, K)        # (b, L, K)
            pool = conv_out.max(axis=1)                 # (b, K)
            logits = pool @ fc_w + fc_b                 # (b, C)

            # softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            grad_logits = (probs / b).astype(np.float32)   # (b, C)

            # ---- backward ----
            # fc gradients
            grad_fc_w = pool.T @ grad_logits + L2 * fc_w   # (K, C)
            grad_fc_b = grad_logits.sum(axis=0)            # (C,)

            # pool gradients: only max positions get gradient
            grad_pool = grad_logits @ fc_w.T               # (b, K)
            # backprop through max pooling
            max_pos = conv_out.argmax(axis=1)              # (b, K)
            grad_conv_out = np.zeros_like(conv_out)        # (b, L, K)
            for i in range(b):
                for k in range(K):
                    grad_conv_out[i, max_pos[i, k], k] = grad_pool[i, k]

            # conv gradients
            grad_conv_out_flat = grad_conv_out.reshape(b * L, K)   # (b*L, K)
            grad_conv_w = grad_conv_out_flat.T @ col + L2 * conv_w  # (K, KERNEL)
            grad_conv_b = grad_conv_out_flat.sum(axis=0)            # (K,)

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # ---- export ----
    magic = 0x434E4E31  # 'CNN1'
    mean32 = mean.astype(np.float32)
    std32 = std.astype(np.float32)
    out = struct.pack("<4i", magic, d, K, C)
    out += mean32.tobytes() + std32.tobytes()
    out += conv_w.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes() + fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class (0 or 1).
 * Weights format: magic 0x434E4E31, int32 d, K, C; float32 mean[d], std[d], conv_w[K][3], conv_b[K], fc_w[K][C], fc_b[C]. */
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
    if (nw < 16 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 64 || C != 2 || K <= 0) { fprintf(stderr, "bad dimensions\n"); return 3; }
    const int KERNEL = 3;
    const int L = d - KERNEL + 1;  // 62
    long expected = 16L + 4L * (2L * d + (long)K * KERNEL + K + (long)K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expect %ld\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 4);
    const float *mean = ptr; ptr += d;
    const float *std  = ptr; ptr += d;
    const float *conv_w = ptr; ptr += (long)K * KERNEL;
    const float *conv_b = ptr; ptr += K;
    const float *fc_w   = ptr; ptr += (long)K * C;
    const float *fc_b   = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(sizeof(float) * d);
    float *pool = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) norm[j] = (xi[j] - mean[j]) / std[j];

        // conv + global max pool
        for (int f = 0; f < K; f++) {
            float maxv = -1e30f;
            for (int p = 0; p < L; p++) {
                float sum = conv_b[f];
                for (int ki = 0; ki < KERNEL; ki++)
                    sum += norm[p + ki] * conv_w[(long)f * KERNEL + ki];
                if (sum > 0.0f && sum > maxv) maxv = sum;
            }
            pool[f] = maxv;
        }

        // fully connected
        for (int c = 0; c < C; c++) {
            float s = fc_b[c];
            for (int f = 0; f < K; f++) s += pool[f] * fc_w[(long)f * C + c];
            scores[c] = s;
        }

        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```