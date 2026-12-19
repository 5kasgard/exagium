```hypothesis
Family: label-cnn1d (1D convolutional net). Anomalies are local temporal patterns: spikes (sharp peaks), level shifts (step edges), frequency changes (altered oscillation). A 1D CNN with small kernels captures these directly, while label-linear uses only per-byte statistics. Expect higher dev accuracy; if not, anomalies lack local structure or the model overfits the 4000 training windows.
```
```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences. python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: Input(64) -> Conv1d(1, 16, k=5, pad=2) -> ReLU -> GlobalAvgPool -> Linear(16, 2).
Exported weights (little-endian float32): magic=0x434E4E31, d=64, C=2, K=16, k=5;
conv_w[16][5], conv_b[16], lin_w[2][16], lin_b[2]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
K, KERNEL = 16, 5  # filters, kernel size
PAD = KERNEL // 2  # 2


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
    assert d == 64
    C = card["classes"]
    assert C == 2

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Normalize bytes to [-1, 1] float32
    Xf = (X.astype(np.float32) - 127.5) / 127.5  # (n, 64)

    rng = np.random.default_rng(SEED)
    # He init for conv
    scale = math.sqrt(2.0 / KERNEL)
    conv_w = (rng.normal(0, scale, (K, KERNEL))).astype(np.float32)
    conv_b = np.zeros(K, np.float32)
    # Xavier for linear
    scale2 = math.sqrt(6.0 / (K + C))
    lin_w = (rng.uniform(-scale2, scale2, (C, K))).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(xb):
        # xb: (b, 64)
        b = xb.shape[0]
        # Conv1d with padding=2: output (b, K, 64)
        xp = np.pad(xb, ((0, 0), (PAD, PAD)), mode='constant')  # (b, 68)
        conv_out = np.zeros((b, K, d), np.float32)
        for i in range(K):
            w = conv_w[i]  # (5,)
            for t in range(d):
                conv_out[:, i, t] = (xp[:, t:t+KERNEL] * w).sum(axis=1)
        conv_out += conv_b.reshape(1, K, 1)
        # ReLU
        relu_out = np.maximum(conv_out, 0)
        # GlobalAvgPool over time -> (b, K)
        gap = relu_out.mean(axis=2)
        # Linear
        logits = gap @ lin_w.T + lin_b
        return logits, relu_out, gap

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return probs / len(yy)  # (b, C)

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = Xf[idx], y[idx]
            logits, relu_out, gap = forward(xb)
            grad_logits = softmax_grad(logits, yb).astype(np.float32)  # (b, C)

            # Linear grads
            grad_lin_w = grad_logits.T @ gap + L2 * lin_w  # (C, K)
            grad_lin_b = grad_logits.sum(axis=0)           # (C,)

            # Gap grad: (b, K)
            grad_gap = grad_logits @ lin_w                 # (b, K)

            # ReLU grad: (b, K, 64)
            grad_relu = grad_gap[:, :, None] / d           # broadcast over time
            grad_relu = grad_relu * (relu_out > 0).astype(np.float32)

            # Conv grads
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = grad_relu.sum(axis=(0, 2))       # (K,)
            xp = np.pad(xb, ((0, 0), (PAD, PAD)), mode='constant')  # (b, 68)
            for i in range(K):
                gi = grad_relu[:, i, :]  # (b, 64)
                for t_idx in range(d):
                    grad_conv_w[i] += (gi[:, None] * xp[:, t_idx:t_idx+KERNEL]).sum(axis=0)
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

    # Export
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<5i", magic, d, C, K, KERNEL)
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += lin_w.astype("<f4").tobytes()
    out += lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0 or 1). */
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
    int d = hd[1], C = hd[2], K = hd[3], KERNEL = hd[4];
    if (d != 64 || C != 2 || K != 16 || KERNEL != 5) { fprintf(stderr, "bad dims\n"); return 3; }
    int PAD = KERNEL / 2;
    long expected = 20L + 4L * ((long)K * KERNEL + K + (long)C * K + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *conv_w = p; p += K * KERNEL;
    const float *conv_b = p; p += K;
    const float *lin_w = p; p += C * K;
    const float *lin_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float xp[64 + 4];   // padded input (68)
    float conv_out[16][64];
    float gap[16];
    float logits[2];
    unsigned char best;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize to [-1, 1] and pad
        for (int j = 0; j < PAD; j++) xp[j] = 0.0f;
        for (int j = 0; j < d; j++) xp[PAD + j] = (xi[j] - 127.5f) / 127.5f;
        for (int j = 0; j < PAD; j++) xp[d + PAD + j] = 0.0f;

        // Conv1d + ReLU
        for (int fi = 0; fi < K; fi++) {
            const float *w = conv_w + fi * KERNEL;
            float b = conv_b[fi];
            for (int t = 0; t < d; t++) {
                float sum = b;
                for (int kk = 0; kk < KERNEL; kk++) sum += xp[t + kk] * w[kk];
                conv_out[fi][t] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // GlobalAvgPool
        for (int fi = 0; fi < K; fi++) {
            float sum = 0.0f;
            for (int t = 0; t < d; t++) sum += conv_out[fi][t];
            gap[fi] = sum / d;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int fi = 0; fi < K; fi++) sum += gap[fi] * lin_w[c * K + fi];
            logits[c] = sum;
        }

        // Argmax
        best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```