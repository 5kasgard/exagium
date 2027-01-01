```hypothesis
Family: anomdft-mlp. Use DFT magnitudes (32 frequencies) of the 64-sample window as features, then a 32-unit ReLU MLP. The signal is a noisy sinusoid; its spectrum is sparse and anomalies (spike, level shift, frequency change) cause distinct spectral distortions. This handcrafted front-end matches the signal structure, and the small MLP adds nonlinear classification. If dev accuracy does not exceed label-linear by >0.5%, the DFT features are insufficient.
```

```python
import json, math, struct, sys
import numpy as np

HIDDEN = 32
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100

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
    N, d = X_bytes.shape
    assert d == 64

    # Quantization: (x+4)/8*255 -> x in [-4,4]
    X_float = (X_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0

    # DFT tables for k=0..31, n=0..63
    K = 32
    cos_table = np.zeros((K, 64), dtype=np.float32)
    sin_table = np.zeros((K, 64), dtype=np.float32)
    for k in range(K):
        for n in range(64):
            angle = 2.0 * np.pi * k * n / 64.0
            cos_table[k, n] = np.cos(angle)
            sin_table[k, n] = np.sin(angle)

    # Magnitude squared features
    real = X_float @ cos_table.T
    imag = X_float @ sin_table.T
    mag2 = real * real + imag * imag

    # Normalize per frequency
    mean = mag2.mean(axis=0).astype(np.float32)
    std = mag2.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Z = (mag2 - mean) / std

    # MLP init
    rng = np.random.default_rng(SEED)
    W1 = (rng.normal(0, np.sqrt(2.0 / K), (K, HIDDEN))).astype(np.float32)
    b1 = np.zeros(HIDDEN, dtype=np.float32)
    W2 = (rng.normal(0, np.sqrt(2.0 / HIDDEN), (HIDDEN, 2))).astype(np.float32)
    b2 = np.zeros(2, dtype=np.float32)

    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n, k_in = Z.shape
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    def softmax_grad(logits, labels):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(labels)), labels] -= 1.0
        return probs / len(labels)

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            h = z @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2
            g = softmax_grad(logits, yy)
            grad_W2 = h_relu.T @ g + L2 * W2
            grad_b2 = g.sum(axis=0)
            grad_h = g @ W2.T
            grad_h[h <= 0] = 0
            grad_W1 = z.T @ grad_h + L2 * W1
            grad_b1 = grad_h.sum(axis=0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save: magic, K, H, C, mean[K], std[K], W1[K*H], b1[H], W2[H*C], b2[C]
    magic = 0x414E4F4D  # 'ANOM'
    out = struct.pack("<4i", magic, K, HIDDEN, 2)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 16 || hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int K = hd[1], H = hd[2], C = hd[3];
    if (K != 32 || H != 32 || C != 2) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 16 + (long)K * 4 * 2 + (long)K * H * 4 + (long)H * 4 + (long)H * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std = mean + K;
    const float *W1 = std + K;
    const float *b1 = W1 + (long)K * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    // Precompute DFT tables
    float cos_table[32][64];
    float sin_table[32][64];
    for (int k = 0; k < 32; k++) {
        for (int n = 0; n < 64; n++) {
            float angle = 2.0f * 3.14159265358979323846f * k * n / 64.0f;
            cos_table[k][n] = cosf(angle);
            sin_table[k][n] = sinf(angle);
        }
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[32];
    float hidden[32];
    float logits[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        float signal[64];
        for (int n = 0; n < 64; n++) {
            signal[n] = (xi[n] / 255.0f) * 8.0f - 4.0f;
        }
        for (int kk = 0; kk < 32; kk++) {
            float real = 0.0f, imag = 0.0f;
            for (int n = 0; n < 64; n++) {
                real += signal[n] * cos_table[kk][n];
                imag += signal[n] * sin_table[kk][n];
            }
            float mag2 = real * real + imag * imag;
            feat[kk] = (mag2 - mean[kk]) / std[kk];
        }
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int kk = 0; kk < K; kk++) {
                sum += feat[kk] * W1[(long)kk * H + h];
            }
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) {
                sum += hidden[h] * W2[(long)h * C + c];
            }
            logits[c] = sum;
        }
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```