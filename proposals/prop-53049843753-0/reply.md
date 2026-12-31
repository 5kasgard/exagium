```hypothesis
We propose a "dct-mlp" family: compute the first 16 DCT-II coefficients of each 64-sample window, standardize them, and classify with a one-hidden-layer MLP (32 ReLU units). The signal is sinusoidal, so DCT concentrates energy in few coefficients, making anomalies (spikes, level shifts, frequency changes) more detectable in the spectral domain. Inference costs ~1300 multiply-adds per item (16×64 DCT + 16×32 + 32×2 MLP), well below CNN costs. If dev accuracy does not exceed label-linear (~0.97) or cost exceeds 10k instructions/item, the approach fails.
```

```python
"""dct-mlp family for anomaly detection: DCT features + small MLP.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

K = 16          # number of DCT coefficients to keep
H = 32          # hidden layer size
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
MAGIC = 0x4443544D  # "DCTM"


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dct_basis(K, N):
    """Return DCT-II basis matrix of shape (K, N) as float32."""
    basis = np.zeros((K, N), dtype=np.float32)
    for k in range(K):
        scale = math.sqrt(2.0 / N) if k > 0 else math.sqrt(1.0 / N)
        for n in range(N):
            basis[k, n] = scale * math.cos(math.pi * k * (n + 0.5) / N)
    return basis


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2

    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Convert bytes to float in [-4, 4]
    X = (X_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0

    # DCT features
    basis = dct_basis(K, d)                # (K, 64)
    X_dct = X @ basis.T                    # (n, K)

    # Standardize per coefficient
    mean = X_dct.mean(axis=0).astype(np.float32)
    std = X_dct.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X_norm = ((X_dct - mean) / std).astype(np.float32)

    # MLP initialization
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (K, H)) * math.sqrt(6.0 / K)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Adam training
    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_batch = X_norm[idx]
            y_batch = y[idx]

            # Forward
            h_pre = x_batch @ W1 + b1
            h = np.maximum(h_pre, 0)
            logits = h @ W2 + b2

            # Softmax gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(y_batch)), y_batch] -= 1.0
            grad_out = (probs / len(y_batch)).astype(np.float32)

            # Backprop
            grad_h = grad_out @ W2.T
            grad_h[h_pre <= 0] = 0.0  # ReLU mask

            grad_W2 = h.T @ grad_out + L2 * W2
            grad_b2 = grad_out.sum(axis=0)
            grad_W1 = x_batch.T @ grad_h + L2 * W1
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

    # Export weights
    # Layout: magic, K, H, C; basis[K*64]; mean[K]; std[K]; W1[K*H]; b1[H]; W2[H*C]; b2[C]
    header = struct.pack("<4i", MAGIC, K, H, C)
    out = header
    out += basis.astype("<f4").tobytes()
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
/* dct-mlp inference: ./infer weights.bin in.rec N
 * Each input record is 64 bytes; output is one byte (class 0 or 1). */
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
    if (nw < 16 || hd[0] != 0x4443544D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int K = hd[1], H = hd[2], C = hd[3];
    if (C != 2 || K != 16 || H != 32) { fprintf(stderr, "unexpected dims\n"); return 3; }

    // Expected weight size: header(16) + basis(K*64*4) + mean(K*4) + std(K*4) + W1(K*H*4) + b1(H*4) + W2(H*C*4) + b2(C*4)
    long expected = 16
        + (long)K * 64 * 4
        + (long)K * 4
        + (long)K * 4
        + (long)K * H * 4
        + (long)H * 4
        + (long)H * C * 4
        + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(wbuf + 16);
    const float *basis = p; p += K * 64;
    const float *mean = p; p += K;
    const float *std = p; p += K;
    const float *W1 = p; p += K * H;
    const float *b1 = p; p += H;
    const float *W2 = p; p += H * C;
    const float *b2 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *dct = malloc(sizeof(float) * K);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Convert bytes to float [-4,4] and compute DCT
        for (int c = 0; c < K; c++) {
            float sum = 0.0f;
            const float *b = basis + c * 64;
            for (int n = 0; n < 64; n++) {
                float val = (xi[n] / 255.0f) * 8.0f - 4.0f;
                sum += val * b[n];
            }
            dct[c] = (sum - mean[c]) / std[c];
        }

        // MLP forward: hidden = ReLU(dct @ W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int c = 0; c < K; c++) sum += dct[c] * W1[c * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // Output logits = hidden @ W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[h * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(dct); free(hidden); free(logits);
    return 0;
}
```