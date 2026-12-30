```hypothesis
Family: dct-mlp (DCT features + 1-hidden-layer MLP). 
Why: Noisy sinusoids are sparse in DCT domain; spikes → high-frequency DCT coefficients, level shifts → DC coefficient, frequency changes → shift in dominant DCT coefficients. A tiny MLP on the first 16 DCT coefficients captures non-linear interactions (e.g., spike+freq-change) that linear models miss. 
Failure signal: dev accuracy ≤ label-linear (≈0.96) or inference cost > 50k instructions/item.
```
```python
"""DCT-MLP family: 64-sample windows -> first 16 DCT-II coeffs -> 16-unit ReLU MLP -> 2-class softmax.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), stdlib+numpy only, single thread."""
import json, math, struct, sys

import numpy as np

K = 16          # number of DCT coefficients (0..K-1)
H = 16          # hidden units
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dct_matrix(n, k):
    """Return orthogonal DCT-II matrix of shape (k, n). Rows 0..k-1."""
    n_arr = np.arange(n, dtype=np.float64)
    k_arr = np.arange(k, dtype=np.float64)[:, None]
    # DCT-II: cos(pi/n * (m+0.5) * k)
    M = np.cos(math.pi / n * (n_arr + 0.5) * k_arr)
    # Orthogonal normalization
    M[0] *= math.sqrt(1.0 / n)
    M[1:] *= math.sqrt(2.0 / n)
    return M.astype(np.float32)  # (k, n)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64
    C = card["classes"]
    assert C == 2

    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Dequantize: byte -> float approx original range [-4, 4]
    # quantized: round((x+4)/8*255) clipped to 0..255
    # inverse: x = byte/255*8 - 4
    scale = 8.0 / 255.0
    X = (X_bytes.astype(np.float32) * scale - 4.0).astype(np.float32)  # (n, 64)

    # DCT projection matrix (fixed, orthogonal)
    P = dct_matrix(d, K)  # (K, 64)
    # Features: X @ P.T -> (n, K)
    Z = X @ P.T  # (n, K), float32

    rng = np.random.default_rng(SEED)
    # MLP init: He for ReLU
    W1 = (rng.uniform(-1, 1, (K, H)) * math.sqrt(6.0 / K)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        # logits: (B, C), yy: (B,)
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]  # (B, K), (B,)
            # Forward
            h_pre = z @ W1 + b1          # (B, H)
            h = np.maximum(h_pre, 0)     # ReLU
            logits = h @ W2 + b2         # (B, C)
            # Gradient
            g = softmax_grad(logits, yy)  # (B, C)
            # Backprop W2, b2
            grad_W2 = h.T @ g + L2 * W2   # (H, C)
            grad_b2 = g.sum(axis=0)       # (C,)
            # Backprop hidden
            gh = g @ W2.T                 # (B, H)
            gh[h_pre <= 0] = 0.0          # ReLU mask
            # Backprop W1, b1
            grad_W1 = z.T @ gh + L2 * W1  # (K, H)
            grad_b1 = gh.sum(axis=0)      # (H,)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    # Magic: 0x4443544D = "DCTM"
    # Format: int32 magic, d, K, H, C; float32 P[K][d], W1[K][H], b1[H], W2[H][C], b2[C]
    header = struct.pack("<5i", 0x4443544D, d, K, H, C)
    body = (
        P.astype("<f4").tobytes() +
        W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes() +
        W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```
```c
/* DCT-MLP inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (quantized samples). Output: 1 byte class (0/1).
 * Weights format: magic 0x4443544D, int32 d,K,H,C; float32 P[K*d], W1[K*H], b1[H], W2[H*C], b2[C]. */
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
    if (nw < 20 || hd[0] != 0x4443544D) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], H = hd[3], C = hd[4];
    if (d != 64 || K != 16 || H != 16 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20L + 4L * ((long)K * d + (long)K * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *P = (const float *)(hd + 5);
    const float *W1 = P + (long)K * d;
    const float *b1 = W1 + (long)K * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * K);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    const float scale = 8.0f / 255.0f;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Dequantize and project to DCT coefficients (feat = P @ x)
        for (int j = 0; j < K; j++) {
            float sum = 0.0f;
            const float *prow = P + (long)j * d;
            for (int m = 0; m < d; m++) {
                float xf = xi[m] * scale - 4.0f;
                sum += prow[m] * xf;
            }
            feat[j] = sum;
        }

        // Hidden layer: hidden = ReLU(feat @ W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int j = 0; j < K; j++) sum += feat[j] * W1[(long)j * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // Output layer: logits = hidden @ W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```