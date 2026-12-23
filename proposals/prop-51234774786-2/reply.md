```hypothesis
Family: label-conv1d – a tiny 1D CNN with global max pooling. The 64-sample windows are quantized noisy sinusoids; anomalies (spikes, level shifts, frequency changes) are local temporal patterns that a linear model cannot capture well. A convolutional layer with a few filters learns to detect these patterns, and global max pooling provides translation invariance. The model has ~150 parameters, so inference is a few thousand FLOPs per item. If dev accuracy does not exceed label-linear by ≥1 pp, the extra complexity is not justified.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
CONV_CH = 16
KERNEL = 5
PAD = KERNEL // 2  # same padding

rng = np.random.default_rng(SEED)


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
    assert d == 64 and C == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Per-position normalization
    X = X_bytes.astype(np.float32)
    mean = X.mean(axis=0)
    std = X.std(axis=0) + 1e-8
    X = (X - mean) / std
    X = X[:, None, :]  # (n, 1, 64)

    # Initialize parameters
    fan_in = KERNEL
    conv_w = (rng.normal(0, math.sqrt(2.0 / fan_in), (CONV_CH, 1, KERNEL)).astype(np.float32))
    conv_b = np.zeros(CONV_CH, np.float32)
    linear_w = (rng.normal(0, math.sqrt(2.0 / CONV_CH), (CONV_CH, C)).astype(np.float32))
    linear_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, linear_w, linear_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(x):
        # x: (B, 1, 64)
        B = x.shape[0]
        # conv
        out = np.zeros((B, CONV_CH, d), np.float32)
        for c in range(CONV_CH):
            w = conv_w[c, 0]
            b = conv_b[c]
            for t in range(d):
                s = 0.0
                for k in range(KERNEL):
                    idx = t + k - PAD
                    if 0 <= idx < d:
                        s += x[:, 0, idx] * w[k]
                out[:, c, t] = s + b
        # ReLU
        np.maximum(out, 0, out=out)
        # global max pool
        pool = out.max(axis=2)  # (B, CONV_CH)
        # linear
        logits = pool @ linear_w + linear_b  # (B, C)
        return logits, pool, out

    def softmax_cross_entropy(logits, y):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(len(y)), y] + 1e-12).mean()
        grad = probs.copy()
        grad[np.arange(len(y)), y] -= 1.0
        grad /= len(y)
        return loss, grad.astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            logits, pool, conv_out = forward(xb)
            loss, dlogits = softmax_cross_entropy(logits, yb)

            # backward
            # linear
            dlinear_w = pool.T @ dlogits + L2 * linear_w
            dlinear_b = dlogits.sum(axis=0)
            dpool = dlogits @ linear_w.T  # (B, CONV_CH)

            # max pool: gradient only to max positions
            dconv_out = np.zeros_like(conv_out)
            for c in range(CONV_CH):
                max_pos = conv_out[:, c, :].argmax(axis=1)
                dconv_out[np.arange(len(yb)), c, max_pos] = dpool[:, c]

            # ReLU
            dconv_out[conv_out <= 0] = 0

            # conv
            dconv_w = np.zeros_like(conv_w)
            dconv_b = np.zeros_like(conv_b)
            for c in range(CONV_CH):
                dconv_b[c] = dconv_out[:, c, :].sum()
                for k in range(KERNEL):
                    # gradient wrt weight k
                    grad = 0.0
                    for t in range(d):
                        idx_t = t + k - PAD
                        if 0 <= idx_t < d:
                            grad += (xb[:, 0, idx_t] * dconv_out[:, c, t]).sum()
                    dconv_w[c, 0, k] = grad + L2 * conv_w[c, 0, k]

            grads = [dconv_w, dconv_b, dlinear_w, dlinear_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # magic: 0x434E4E31 ('CNN1')
    # int32: d, C, CONV_CH, KERNEL
    # float32: mean[d], std[d], conv_w[CONV_CH*KERNEL], conv_b[CONV_CH], linear_w[CONV_CH*C], linear_b[C]
    magic = 0x434E4E31
    header = struct.pack("<5i", magic, d, C, CONV_CH, KERNEL)
    body = (
        mean.astype("<f4").tobytes() +
        std.astype("<f4").tobytes() +
        conv_w.reshape(-1).astype("<f4").tobytes() +
        conv_b.astype("<f4").tobytes() +
        linear_w.reshape(-1).astype("<f4").tobytes() +
        linear_b.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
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
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], C = hd[2], CONV_CH = hd[3], KERNEL = hd[4];
    int PAD = KERNEL / 2;
    if (d != 64 || C != 2 || CONV_CH != 16 || KERNEL != 5) {
        fprintf(stderr, "unexpected dimensions\n"); return 3;
    }
    size_t expected = 20 +
        2 * d * 4 +                           // mean, std
        CONV_CH * KERNEL * 4 + CONV_CH * 4 +  // conv_w, conv_b
        CONV_CH * C * 4 + C * 4;              // linear_w, linear_b
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *ptr = (const float *)(wb + 20);
    const float *mean = ptr; ptr += d;
    const float *std = ptr; ptr += d;
    const float *conv_w = ptr; ptr += CONV_CH * KERNEL;
    const float *conv_b = ptr; ptr += CONV_CH;
    const float *linear_w = ptr; ptr += CONV_CH * C;
    const float *linear_b = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float conv_out[CONV_CH * d];
    float pool[CONV_CH];
    float logits[C];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        float xnorm[d];
        for (int j = 0; j < d; j++) xnorm[j] = (xi[j] - mean[j]) / std[j];

        // convolution + ReLU
        for (int c = 0; c < CONV_CH; c++) {
            const float *w = conv_w + c * KERNEL;
            float b = conv_b[c];
            for (int t = 0; t < d; t++) {
                float sum = b;
                for (int kk = 0; kk < KERNEL; kk++) {
                    int idx = t + kk - PAD;
                    if (idx >= 0 && idx < d) sum += xnorm[idx] * w[kk];
                }
                conv_out[c * d + t] = sum > 0 ? sum : 0;
            }
        }

        // global max pool
        for (int c = 0; c < CONV_CH; c++) {
            float m = conv_out[c * d];
            for (int t = 1; t < d; t++) {
                float v = conv_out[c * d + t];
                if (v > m) m = v;
            }
            pool[c] = m;
        }

        // linear
        for (int cl = 0; cl < C; cl++) {
            float s = linear_b[cl];
            for (int c = 0; c < CONV_CH; c++) s += pool[c] * linear_w[c * C + cl];
            logits[cl] = s;
        }

        // argmax
        unsigned char best = 0;
        for (int cl = 1; cl < C; cl++) if (logits[cl] > logits[best]) best = cl;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```