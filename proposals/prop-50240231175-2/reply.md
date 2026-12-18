```hypothesis
Family: label-tcn (tiny 1D CNN). A single convolutional layer (16 filters, kernel 5, padding 2), ReLU, global max pooling, and a linear classifier. This captures local temporal patterns (spikes, level shifts, frequency changes) better than per-position linear embeddings while staying tiny (~130 params) and fast (≈5k multiply-adds per item). If dev accuracy does not exceed label-linear by ≥0.5%, the hypothesis fails.
```
```python
import json, math, struct, sys
import numpy as np

# Architecture hyperparameters
IN_LEN = 64
IN_CH = 1
OUT_CH = 16
KERNEL = 5
PAD = 2
CLASSES = 2
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == IN_LEN
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, IN_LEN)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Normalize to [-1, 1]
    Xf = (X.astype(np.float32) - 127.5) / 127.5  # (n, 64)

    rng = np.random.default_rng(SEED)
    # He initialization for conv weights
    conv_w = rng.normal(0, math.sqrt(2.0 / (IN_CH * KERNEL)), (OUT_CH, IN_CH, KERNEL)).astype(np.float32)
    conv_b = np.zeros(OUT_CH, np.float32)
    # Linear layer
    fc_w = rng.normal(0, math.sqrt(2.0 / OUT_CH), (CLASSES, OUT_CH)).astype(np.float32)
    fc_b = np.zeros(CLASSES, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # Pre-pad input once
    X_pad = np.pad(Xf[:, None, :], ((0,0),(0,0),(PAD,PAD)), mode='constant')  # (n,1,64+2PAD)

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = X_pad[idx]          # (B,1,68)
            yb = y[idx]             # (B,)
            B = x.shape[0]

            # Forward conv
            conv_out = np.zeros((B, OUT_CH, IN_LEN), np.float32)
            for c in range(OUT_CH):
                w = conv_w[c]       # (1,5)
                for p in range(IN_LEN):
                    window = x[:, :, p:p+KERNEL]   # (B,1,5)
                    conv_out[:, c, p] = np.sum(window * w, axis=(1,2)) + conv_b[c]

            relu_out = np.maximum(conv_out, 0)

            # Global max pooling + store indices
            pool_out = np.zeros((B, OUT_CH), np.float32)
            pool_idx = np.zeros((B, OUT_CH), np.int32)
            for c in range(OUT_CH):
                max_idx = np.argmax(relu_out[:, c, :], axis=1)
                pool_out[:, c] = relu_out[np.arange(B), c, max_idx]
                pool_idx[:, c] = max_idx

            # Linear
            logits = pool_out @ fc_w.T + fc_b   # (B,2)
            # Softmax cross-entropy
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # Gradient of loss w.r.t logits
            dlogits = probs
            dlogits[np.arange(B), yb] -= 1.0
            dlogits /= B

            # Backward linear
            dfc_w = dlogits.T @ pool_out
            dfc_b = dlogits.sum(axis=0)
            dpool = dlogits @ fc_w   # (B, OUT_CH)

            # Backward max pooling
            drelu = np.zeros_like(relu_out)
            for c in range(OUT_CH):
                drelu[np.arange(B), c, pool_idx[:, c]] = dpool[:, c]

            # Backward ReLU
            dconv = drelu * (conv_out > 0)

            # Backward conv
            dconv_w = np.zeros_like(conv_w)
            dconv_b = np.zeros_like(conv_b)
            for c in range(OUT_CH):
                for p in range(IN_LEN):
                    window = x[:, :, p:p+KERNEL]   # (B,1,5)
                    grad = dconv[:, c, p][:, None, None]  # (B,1,1)
                    dconv_w[c] += np.sum(window * grad, axis=0)
                dconv_b[c] = dconv[:, c].sum()

            grads = [dconv_w, dconv_b, dfc_w, dfc_b]

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                g += L2 * p
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Save weights
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<iiiiii", magic, IN_LEN, IN_CH, OUT_CH, KERNEL, CLASSES)
    blob = header
    blob += conv_w.astype("<f4").tobytes()
    blob += conv_b.astype("<f4").tobytes()
    blob += fc_w.astype("<f4").tobytes()
    blob += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(blob)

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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int in_len = hd[1], in_ch = hd[2], out_ch = hd[3], kernel = hd[4], classes = hd[5];
    if (in_len != 64 || in_ch != 1 || out_ch != 16 || kernel != 5 || classes != 2) {
        fprintf(stderr, "unexpected architecture\n"); return 3;
    }
    int pad = 2;
    int padded_len = in_len + 2 * pad;  // 68
    size_t expected = 24
        + (size_t)out_ch * in_ch * kernel * 4
        + (size_t)out_ch * 4
        + (size_t)classes * out_ch * 4
        + (size_t)classes * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 6);
    const float *conv_w = p; p += out_ch * in_ch * kernel;
    const float *conv_b = p; p += out_ch;
    const float *fc_w = p; p += classes * out_ch;
    const float *fc_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(out_ch * in_len * sizeof(float));
    float *relu_out = malloc(out_ch * in_len * sizeof(float));
    float *pool_out = malloc(out_ch * sizeof(float));
    float *logits = malloc(classes * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != in_len) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, in_len); return 3; }

        // Normalize input to [-1,1] and pad
        float x_pad[68];
        for (int j = 0; j < pad; j++) x_pad[j] = 0.0f;
        for (int j = 0; j < in_len; j++) x_pad[pad + j] = (xi[j] - 127.5f) / 127.5f;
        for (int j = 0; j < pad; j++) x_pad[padded_len - pad + j] = 0.0f;

        // Convolution + ReLU
        for (int c = 0; c < out_ch; c++) {
            const float *w = conv_w + c * kernel;
            float b = conv_b[c];
            for (int t = 0; t < in_len; t++) {
                float sum = b;
                for (int kk = 0; kk < kernel; kk++) {
                    sum += x_pad[t + kk] * w[kk];
                }
                conv_out[c * in_len + t] = sum;
                relu_out[c * in_len + t] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global max pooling
        for (int c = 0; c < out_ch; c++) {
            float maxv = -1e30f;
            for (int t = 0; t < in_len; t++) {
                float v = relu_out[c * in_len + t];
                if (v > maxv) maxv = v;
            }
            pool_out[c] = maxv;
        }

        // Linear layer
        for (int cl = 0; cl < classes; cl++) {
            float sum = fc_b[cl];
            for (int c = 0; c < out_ch; c++) {
                sum += pool_out[c] * fc_w[cl * out_ch + c];
            }
            logits[cl] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int cl = 1; cl < classes; cl++) if (logits[cl] > logits[best]) best = (unsigned char)cl;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```