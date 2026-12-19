```hypothesis
Family: label-conv1d (tiny 1D convolution with global average pooling).
Why: Anomalies (spikes, level shifts, frequency changes) are local temporal patterns. A small 1D convolution (kernel=3, 8 filters) shares weights across time, detecting these patterns with far fewer parameters than the per-position lookup tables of label-linear, while capturing translation invariance. Global average pooling summarises the whole window, and a final dense layer maps to two classes. This should beat linear on accuracy at lower CPU cost.
Failure: If anomalies require long-range dependencies (e.g. frequency change only visible over many cycles) the kernel size 3 may be insufficient, and the model could underfit relative to the linear baseline.
```

```python
"""label-conv1d: 1D convolution (kernel=3, 8 filters) + global avg pool + dense.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Weights format (little-endian):
  int32 magic=0x434E5631, d=64, K=3, C1=8, C=2
  float32 conv_w[C1][K], conv_b[C1], dense_w[C1][C], dense_b[C]
"""
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 200
K = 3          # kernel size
C1 = 8         # number of filters
NORM = 127.5   # byte normalization: (x - NORM) / NORM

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
    n, d = X.shape
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)
    # Normalize input to [-1, 1]
    Xf = (X.astype(np.float32) - NORM) / NORM  # (n, 64)

    # Initialize weights
    conv_w = rng.normal(0, math.sqrt(2.0 / K), size=(C1, K)).astype(np.float32)
    conv_b = np.zeros(C1, np.float32)
    dense_w = rng.normal(0, math.sqrt(2.0 / C1), size=(C1, C)).astype(np.float32)
    dense_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, dense_w, dense_b]
    grads = [np.zeros_like(p) for p in params]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Precompute convolution indices
    L = d - K + 1  # 62

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xf[idx]          # (b, 64)
            yy = y[idx]          # (b,)
            b = x.shape[0]

            # Forward
            # Conv: (b, L, C1)
            conv_out = np.zeros((b, L, C1), np.float32)
            for c in range(C1):
                for i in range(K):
                    conv_out[:, :, c] += x[:, i:i+L] * conv_w[c, i]
            conv_out += conv_b
            relu_out = np.maximum(conv_out, 0)  # ReLU
            # Global average pool: (b, C1)
            pool_out = relu_out.mean(axis=1)
            # Dense: (b, C)
            logits = pool_out @ dense_w + dense_b

            # Softmax cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # Gradient of loss w.r.t logits
            dlogits = probs.copy()
            dlogits[np.arange(b), yy] -= 1.0
            dlogits /= b

            # Backward dense
            ddense_w = pool_out.T @ dlogits + L2 * dense_w
            ddense_b = dlogits.sum(axis=0)
            dpool = dlogits @ dense_w.T  # (b, C1)

            # Backward pool (average)
            drelu = dpool[:, np.newaxis, :] / L  # (b, 1, C1) -> broadcast to (b, L, C1)

            # Backward ReLU
            drelu[relu_out == 0] = 0

            # Backward conv
            dconv_w = np.zeros_like(conv_w)
            dconv_b = np.zeros_like(conv_b)
            for c in range(C1):
                dconv_b[c] = drelu[:, :, c].sum()
                for i in range(K):
                    dconv_w[c, i] = (x[:, i:i+L] * drelu[:, :, c]).sum()
            dconv_w += L2 * conv_w

            # Adam update
            t += 1
            all_grads = [dconv_w, dconv_b, ddense_w, ddense_b]
            for i, (p, g) in enumerate(zip(params, all_grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    magic = 0x434E5631  # 'CNV1'
    header = struct.pack("<5i", magic, d, K, C1, C)
    body = (conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            dense_w.astype("<f4").tobytes() +
            dense_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: one byte class (0 or 1). */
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
    if (nw < 20 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C1 = hd[3], C = hd[4];
    if (d != 64 || K != 3 || C1 != 8 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 20 + 4L * (C1 * K + C1 + C1 * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *conv_w = (const float *)(hd + 5);
    const float *conv_b = conv_w + C1 * K;
    const float *dense_w = conv_b + C1;
    const float *dense_b = dense_w + C1 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(L * C1 * sizeof(float));  // L = d - K + 1 = 62
    float *pool = malloc(C1 * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    int L = d - K + 1;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize input to [-1, 1]
        float in_f[64];
        for (int j = 0; j < d; j++) in_f[j] = (xi[j] - 127.5f) / 127.5f;

        // Convolution + ReLU
        for (int c = 0; c < C1; c++) {
            float sum = conv_b[c];
            for (int l = 0; l < L; l++) {
                float acc = sum;
                for (int kk = 0; kk < K; kk++) acc += in_f[l + kk] * conv_w[c * K + kk];
                conv_out[l * C1 + c] = acc > 0 ? acc : 0;
            }
        }

        // Global average pooling
        for (int c = 0; c < C1; c++) {
            float s = 0;
            for (int l = 0; l < L; l++) s += conv_out[l * C1 + c];
            pool[c] = s / L;
        }

        // Dense
        for (int c = 0; c < C; c++) {
            float s = dense_b[c];
            for (int u = 0; u < C1; u++) s += pool[u] * dense_w[u * C + c];
            logits[c] = s;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```