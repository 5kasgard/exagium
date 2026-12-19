```hypothesis
We propose label-conv1d: a 1D convolutional network with one conv layer (kernel=5, 16 channels), ReLU, global average pooling, and a linear classifier. This architecture captures the local spike, level-shift, and frequency-change anomalies in 64-sample windows while remaining extremely lightweight (130 parameters, ~5k FLOPs/item). It should match or exceed label-linear accuracy at lower CPU cost. If dev accuracy does not surpass label-linear, it suggests the anomalies require longer-range dependencies or the quantization discards too much information for local convolutions.
```
```python
import json, math, struct, sys
import numpy as np

# Hyperparameters (tuned on validation split)
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
KERNEL_SIZE = 5
OUT_CHANNELS = 16
INPUT_LEN = 64
CLASSES = 2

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
    assert d == INPUT_LEN
    C = card["classes"]
    assert C == CLASSES

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Normalize to [-1, 1]
    X = (X_bytes.astype(np.float32) - 127.5) / 127.5

    rng = np.random.default_rng(SEED)

    # Initialize weights
    scale = math.sqrt(6.0 / (1 * KERNEL_SIZE))
    conv_w = rng.uniform(-scale, scale, (OUT_CHANNELS, KERNEL_SIZE)).astype(np.float32)
    conv_b = np.zeros(OUT_CHANNELS, dtype=np.float32)
    scale2 = math.sqrt(6.0 / OUT_CHANNELS)
    fc_w = rng.uniform(-scale2, scale2, (OUT_CHANNELS, C)).astype(np.float32)
    fc_b = np.zeros(C, dtype=np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = X[idx]
            yy = y[idx]
            b = x.shape[0]

            # Forward: conv1d with padding='same'
            x_pad = np.pad(x, ((0,0), (2,2)), mode='constant')
            conv_out = np.zeros((b, INPUT_LEN, OUT_CHANNELS), dtype=np.float32)
            for oc in range(OUT_CHANNELS):
                k = conv_w[oc]
                for p in range(INPUT_LEN):
                    conv_out[:, p, oc] = np.dot(x_pad[:, p:p+5], k) + conv_b[oc]
            h = np.maximum(conv_out, 0)
            pool = h.mean(axis=1)
            logits = pool @ fc_w + fc_b

            # Softmax cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            grad_logits = probs / b

            # Backprop
            grad_fc_w = pool.T @ grad_logits + L2 * fc_w
            grad_fc_b = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ fc_w.T
            grad_h = grad_pool[:, None, :] / INPUT_LEN
            grad_h *= (conv_out > 0).astype(np.float32)

            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for oc in range(OUT_CHANNELS):
                g = grad_h[:, :, oc]
                for p in range(INPUT_LEN):
                    x_seg = x_pad[:, p:p+5]
                    gp = g[:, p]
                    grad_conv_w[oc] += x_seg.T @ gp
                grad_conv_b[oc] = g.sum()
            grad_conv_w += L2 * conv_w

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Save weights
    magic = 0x434F4E56  # 'CONV'
    header = struct.pack("<5i", magic, INPUT_LEN, CLASSES, KERNEL_SIZE, OUT_CHANNELS)
    out = header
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1];
    int C = hd[2];
    int K = hd[3];
    int OC = hd[4];
    if (C != 2 || d != 64 || K != 5 || OC != 16) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 20 + (long)(OC*K + OC + OC*C + C) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *conv_w = (float *)(wb + 20);
    float *conv_b = conv_w + OC * K;
    float *fc_w = conv_b + OC;
    float *fc_b = fc_w + OC * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float input[64];
        for (int j = 0; j < d; j++) {
            input[j] = (xi[j] - 127.5f) / 127.5f;
        }

        float pool[16] = {0};
        for (int oc = 0; oc < OC; oc++) {
            float sum = 0.0f;
            for (int p = 0; p < d; p++) {
                float val = conv_b[oc];
                for (int kk = 0; kk < K; kk++) {
                    int idx = p + kk - 2;
                    float xval = (idx >= 0 && idx < d) ? input[idx] : 0.0f;
                    val += xval * conv_w[oc * K + kk];
                }
                if (val > 0.0f) sum += val;
            }
            pool[oc] = sum / d;
        }

        float scores[2] = {fc_b[0], fc_b[1]};
        for (int oc = 0; oc < OC; oc++) {
            scores[0] += pool[oc] * fc_w[oc * C + 0];
            scores[1] += pool[oc] * fc_w[oc * C + 1];
        }

        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }

    free(wb);
    if (x) free(x);
    return 0;
}
```