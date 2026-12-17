```hypothesis
Family: label-cnn1d (1D CNN with 8 filters, kernel 3, global average pooling, linear head).
Why: Anomalies are local temporal patterns (spikes, frequency shifts) that a per-byte linear model cannot capture. A tiny CNN learns shift-invariant detectors for these patterns with only ~50 parameters, adding negligible compute (≈2000 FLOPs/item) over label-linear.
Failure: If dev accuracy does not exceed label-linear by ≥1% (or matches at higher cost), the hypothesis is wrong.
```

```python
import json, math, struct, sys

import numpy as np

# Architecture (hardcoded in infer.c as well)
IN_CH = 1
OUT_CH = 8
KERNEL = 3
STRIDE = 1
PADDING = 1
NUM_CLASSES = 2
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
MAGIC = 0x434E4E31  # 'CNN1'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def im2col(x, kernel, stride, padding):
    # x: (N, L, C_in) -> (N, L_out, C_in * kernel)
    N, L, C = x.shape
    L_out = (L + 2 * padding - kernel) // stride + 1
    col = np.zeros((N, L_out, C * kernel), dtype=np.float32)
    for n in range(N):
        for l_out in range(L_out):
            l_start = l_out * stride - padding
            for k in range(kernel):
                l_in = l_start + k
                if 0 <= l_in < L:
                    col[n, l_out, k*C:(k+1)*C] = x[n, l_in]
    return col

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64
    C = card["classes"]
    assert C == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Normalize to [-1, 1]
    X = (X_bytes.astype(np.float32) - 127.5) / 127.5
    X = X.reshape(n, d, 1)  # (N, L, 1)

    rng = np.random.default_rng(SEED)

    # Weight shapes
    conv_w = rng.normal(0, math.sqrt(2.0 / (IN_CH * KERNEL)), (OUT_CH, IN_CH, KERNEL)).astype(np.float32)
    conv_b = np.zeros(OUT_CH, np.float32)
    fc_w = rng.normal(0, math.sqrt(2.0 / OUT_CH), (NUM_CLASSES, OUT_CH)).astype(np.float32)
    fc_b = np.zeros(NUM_CLASSES, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Precompute im2col indices for speed
    L_out = (d + 2 * PADDING - KERNEL) // STRIDE + 1  # 64
    # We'll do im2col per batch

    def forward(X_batch):
        # X_batch: (B, L, 1)
        B = X_batch.shape[0]
        col = im2col(X_batch, KERNEL, STRIDE, PADDING)  # (B, L_out, KERNEL)
        # conv: (B, L_out, OUT_CH)
        conv_out = col @ conv_w.reshape(-1, OUT_CH).T + conv_b  # (B, L_out, OUT_CH)
        relu_out = np.maximum(conv_out, 0)
        # global average pooling
        pooled = relu_out.mean(axis=1)  # (B, OUT_CH)
        logits = pooled @ fc_w.T + fc_b  # (B, 2)
        return logits, pooled, relu_out, col

    def softmax_cross_entropy(logits, y_batch):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(len(y_batch)), y_batch] + 1e-12).mean()
        grad = probs.copy()
        grad[np.arange(len(y_batch)), y_batch] -= 1.0
        grad /= len(y_batch)
        return loss, grad, probs

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            X_batch = X[idx]
            y_batch = y[idx]
            logits, pooled, relu_out, col = forward(X_batch)
            loss, grad_logits, probs = softmax_cross_entropy(logits, y_batch)

            # Backprop
            # fc layer
            grad_fc_w = grad_logits.T @ pooled + L2 * fc_w
            grad_fc_b = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ fc_w  # (B, OUT_CH)

            # pooling: average over L_out
            grad_relu = grad_pooled[:, None, :] / L_out  # (B, 1, OUT_CH) broadcast to (B, L_out, OUT_CH)

            # ReLU
            grad_relu = grad_relu * (relu_out > 0)

            # conv
            # grad_conv_w: (OUT_CH, IN_CH*KERNEL)
            grad_conv_w = np.zeros_like(conv_w)
            for b in range(len(idx)):
                # col[b]: (L_out, KERNEL), grad_relu[b]: (L_out, OUT_CH)
                grad_conv_w += grad_relu[b].T @ col[b]  # (OUT_CH, KERNEL)
            grad_conv_w = grad_conv_w.reshape(OUT_CH, IN_CH, KERNEL) + L2 * conv_w
            grad_conv_b = grad_relu.sum(axis=(0,1))

            # col gradient not needed further

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    out = struct.pack("<I", MAGIC)
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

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

#define IN_CH 1
#define OUT_CH 8
#define KERNEL 3
#define STRIDE 1
#define PADDING 1
#define NUM_CLASSES 2
#define LEN 64
#define L_OUT ((LEN + 2*PADDING - KERNEL)/STRIDE + 1)  // 64
#define MAGIC 0x434E4E31

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    uint32_t *magic = (uint32_t *)wb;
    if (nw < 4 || *magic != MAGIC) { fprintf(stderr, "bad weights magic\n"); return 3; }
    const float *p = (const float *)(wb + 4);
    const float *conv_w = p; p += OUT_CH * IN_CH * KERNEL;  // 24
    const float *conv_b = p; p += OUT_CH;                    // 8
    const float *fc_w = p; p += NUM_CLASSES * OUT_CH;        // 16
    const float *fc_b = p; p += NUM_CLASSES;                 // 2
    size_t expected = 4 + (OUT_CH*IN_CH*KERNEL + OUT_CH + NUM_CLASSES*OUT_CH + NUM_CLASSES) * sizeof(float);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Buffers
    float input[LEN];
    float col[L_OUT][KERNEL];          // im2col buffer
    float conv_out[L_OUT][OUT_CH];
    float relu_out[L_OUT][OUT_CH];
    float pooled[OUT_CH];
    float logits[NUM_CLASSES];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != LEN) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, LEN); return 3; }
        // Normalize to [-1,1]
        for (int j = 0; j < LEN; j++) input[j] = (xi[j] - 127.5f) / 127.5f;

        // im2col
        for (int l_out = 0; l_out < L_OUT; l_out++) {
            int l_start = l_out * STRIDE - PADDING;
            for (int kk = 0; kk < KERNEL; kk++) {
                int l_in = l_start + kk;
                if (0 <= l_in && l_in < LEN) col[l_out][kk] = input[l_in];
                else col[l_out][kk] = 0.0f;
            }
        }

        // Convolution + bias
        for (int l_out = 0; l_out < L_OUT; l_out++) {
            for (int oc = 0; oc < OUT_CH; oc++) {
                float sum = conv_b[oc];
                for (int kk = 0; kk < KERNEL; kk++) {
                    sum += col[l_out][kk] * conv_w[oc * KERNEL + kk];
                }
                conv_out[l_out][oc] = sum;
            }
        }

        // ReLU
        for (int l_out = 0; l_out < L_OUT; l_out++) {
            for (int oc = 0; oc < OUT_CH; oc++) {
                relu_out[l_out][oc] = conv_out[l_out][oc] > 0.0f ? conv_out[l_out][oc] : 0.0f;
            }
        }

        // Global average pooling
        for (int oc = 0; oc < OUT_CH; oc++) {
            float sum = 0.0f;
            for (int l_out = 0; l_out < L_OUT; l_out++) sum += relu_out[l_out][oc];
            pooled[oc] = sum / L_OUT;
        }

        // Linear layer
        for (int c = 0; c < NUM_CLASSES; c++) {
            float sum = fc_b[c];
            for (int oc = 0; oc < OUT_CH; oc++) {
                sum += pooled[oc] * fc_w[c * OUT_CH + oc];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < NUM_CLASSES; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```