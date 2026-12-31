```hypothesis
The anomaly task involves local temporal patterns (spikes, level shifts, frequency changes) that a linear per-byte model cannot capture. A tiny 1D convolution (kernel=3, 4 channels) with global average pooling and a linear head learns local motifs with only 26 learnable weights + 128 normalization params. It should beat label-linear accuracy by >1% at far lower inference cost (≈200 FLOPs/item). If dev accuracy does not exceed label-linear by at least 1%, the model fails to capture the relevant patterns.
```
```python
"""label-tcn: tiny 1D convolution for anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x54434E31, d=64, kernel=3, C_out=4, classes=2;
float32 mean[64], std[64], conv_w[4][3], conv_b[4], lin_w[2][4], lin_b[2]."""
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 600000, 200
KERNEL, C_OUT = 3, 4  # fixed architecture

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X_bytes.shape
    assert d == 64 and card["classes"] == 2

    rng = np.random.default_rng(SEED)

    # per-position normalization (ordinal)
    X = X_bytes.astype(np.float32)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X = (X - mean) / std  # (n, 64)

    # parameters
    conv_w = (rng.uniform(-1, 1, (C_OUT, KERNEL)) * math.sqrt(6.0 / KERNEL)).astype(np.float32)
    conv_b = np.zeros(C_OUT, np.float32)
    lin_w = (rng.uniform(-1, 1, (2, C_OUT)) * math.sqrt(6.0 / C_OUT)).astype(np.float32)
    lin_b = np.zeros(2, np.float32)
    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]          # (b, 64)
            yy = y[idx]         # (b,)
            b = x.shape[0]

            # forward
            # conv: (b, 64) -> (b, C_OUT, 62)
            conv_out = np.zeros((b, C_OUT, d - KERNEL + 1), np.float32)
            for c in range(C_OUT):
                for k in range(KERNEL):
                    conv_out[:, c, :] += x[:, k:k + d - KERNEL + 1] * conv_w[c, k]
            conv_out += conv_b.reshape(1, C_OUT, 1)
            h = np.maximum(conv_out, 0)  # ReLU
            # global average pooling
            pool = h.mean(axis=2)        # (b, C_OUT)
            # linear
            logits = pool @ lin_w.T + lin_b  # (b, 2)

            # softmax cross-entropy gradient
            max_log = logits.max(axis=1, keepdims=True)
            exp_log = np.exp(logits - max_log)
            probs = exp_log / exp_log.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            grad_logits = probs / b  # (b, 2)

            # backward
            grad_lin_w = grad_logits.T @ pool + L2 * lin_w
            grad_lin_b = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ lin_w  # (b, C_OUT)
            grad_h = grad_pool[:, :, None] / (d - KERNEL + 1)  # (b, C_OUT, 1) broadcast over time
            grad_h = grad_h * (conv_out > 0)  # ReLU grad
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for c in range(C_OUT):
                grad_conv_b[c] = grad_h[:, c, :].sum()
                for k in range(KERNEL):
                    grad_conv_w[c, k] = (grad_h[:, c, :] * x[:, k:k + d - KERNEL + 1]).sum()
            grad_conv_w += L2 * conv_w

            grads = [grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    # magic, d, kernel, C_out, classes
    head = struct.pack("<5i", 0x54434E31, d, KERNEL, C_OUT, 2)
    body = (mean.astype("<f4").tobytes() +
            std.astype("<f4").tobytes() +
            conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            lin_w.astype("<f4").tobytes() +
            lin_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(head + body)

if __name__ == "__main__":
    main()
```
```c
/* label-tcn inference: ./infer weights.bin in.rec N
 * Tiny 1D conv (kernel=3, 4 ch) + global avg pool + linear. Input: 64 bytes. Output: 1 byte class. */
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
    if (nw < 20 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], kernel = hd[2], C_out = hd[3], classes = hd[4];
    if (d != 64 || kernel != 3 || C_out != 4 || classes != 2) { fprintf(stderr, "bad architecture\n"); return 3; }
    long expected = 20L + 4L * (2L * d + (long)C_out * kernel + C_out + (long)classes * C_out + classes);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)C_out * kernel;
    const float *lin_w = conv_b + C_out;
    const float *lin_b = lin_w + (long)classes * C_out;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float norm[64];
    float conv_out[4][62];
    float pool[4];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) norm[j] = (xi[j] - mean[j]) / std[j];

        // conv + ReLU
        for (int c = 0; c < C_out; c++) {
            for (int t = 0; t < d - kernel + 1; t++) {
                float acc = conv_b[c];
                for (int kk = 0; kk < kernel; kk++)
                    acc += norm[t + kk] * conv_w[c * kernel + kk];
                conv_out[c][t] = acc > 0 ? acc : 0;
            }
        }

        // global average pooling
        for (int c = 0; c < C_out; c++) {
            float sum = 0;
            for (int t = 0; t < d - kernel + 1; t++) sum += conv_out[c][t];
            pool[c] = sum / (d - kernel + 1);
        }

        // linear
        for (int cl = 0; cl < classes; cl++) {
            float acc = lin_b[cl];
            for (int c = 0; c < C_out; c++) acc += pool[c] * lin_w[cl * C_out + c];
            logits[cl] = acc;
        }

        // argmax (first max wins)
        unsigned char best = 0;
        for (int cl = 1; cl < classes; cl++)
            if (logits[cl] > logits[best]) best = (unsigned char)cl;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```