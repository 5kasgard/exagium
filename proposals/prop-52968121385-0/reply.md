```hypothesis
Family: dctmlp (DCT features + 1-hidden-layer MLP). The 64-sample windows are quantized noisy sinusoids; DCT-II provides near-optimal energy compaction for sinusoids, concentrating signal energy in the first few coefficients while anomalies (spikes, level shifts, frequency changes) spread energy across coefficients. A small MLP (K=16 DCT coeffs → H=32 ReLU → 2 classes) on standardized DCT features captures non-linear anomaly signatures efficiently. Failure: dev accuracy ≤ 0.9695 (linear baseline) or inference cost >2× label-linear.
```

```python
"""dctmlp: DCT feature extractor + 1-hidden-layer MLP for anomaly detection on quantized sinusoids.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Encoding: per-window orthonormal DCT-II (first K=16 coeffs), standardized on train, then MLP (H=32 ReLU).
Exported: int32 magic 0x44435431, d, K, H, C; float32 L[K][d][256] (precomputed basis*byte/std), W1[K][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

K, H = 16, 32
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x44435431  # 'DCT1' little-endian


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dct_basis(N, K):
    """Orthonormal DCT-II basis [K, N]."""
    n = np.arange(N, dtype=np.float64) + 0.5
    k = np.arange(K, dtype=np.float64)[:, None]
    basis = np.cos(np.pi / N * n * k)
    basis[0] *= math.sqrt(1.0 / N)
    basis[1:] *= math.sqrt(2.0 / N)
    return basis.astype(np.float32)  # [K, N]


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

    # Byte to float: x = (v/255)*8 - 4
    X_float = (X_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0  # [n, d]

    # DCT basis
    basis = dct_basis(d, K)  # [K, d]

    # Compute raw DCT features for all training samples
    F_raw = X_float @ basis.T  # [n, K]

    # Standardize per coefficient
    mean_k = F_raw.mean(axis=0)  # [K]
    std_k = F_raw.std(axis=0)    # [K]
    std_k[std_k == 0] = 1.0
    F_std = (F_raw - mean_k) / std_k  # [n, K]

    # Build lookup table L[k, j, v] = basis[k, j] * ((v/255)*8 - 4) / std_k
    v_vals = (np.arange(256, dtype=np.float32) / 255.0) * 8.0 - 4.0  # [256]
    L = basis[:, :, None] * (v_vals[None, None, :] / std_k[:, None, None])  # [K, d, 256]

    # Feature bias (baked into MLP first-layer bias later): b1_feat[k] = -mean_k / std_k
    b1_feat = -mean_k / std_k  # [K]

    # MLP initialization
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (K, H)) * math.sqrt(6.0 / K)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    # Absorb feature bias into b1: b1[h] += sum_k b1_feat[k] * W1[k, h]
    b1 += b1_feat @ W1

    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            f, yy = F_std[idx], y[idx]

            # Forward
            h_pre = f @ W1 + b1
            h = np.maximum(h_pre, 0)
            logits = h @ W2 + b2

            # Backward
            g = softmax_grad(logits, yy)  # [B, C]
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(axis=0)
            gh = g @ W2.T  # [B, H]
            gh[h_pre <= 0] = 0  # ReLU mask
            grad_W1 = f.T @ gh + L2 * W1
            grad_b1 = gh.sum(axis=0)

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
    # Order: L[K, d, 256], W1[K, H], b1[H], W2[H, C], b2[C]
    header = struct.pack("<5i", MAGIC, d, K, H, C)
    body = (
        L.astype("<f4").tobytes() +
        params[0].astype("<f4").tobytes() +  # W1
        params[1].astype("<f4").tobytes() +  # b1
        params[2].astype("<f4").tobytes() +  # W2
        params[3].astype("<f4").tobytes()    # b2
    )
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* dctmlp inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights format: int32 magic(0x44435431), d, K, H, C; float32 L[K][d][256], W1[K][H], b1[H], W2[H][C], b2[C]. */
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
    if (nw < 20 || hd[0] != 0x44435431) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], H = hd[3], C = hd[4];
    if (d != 64 || K != 16 || H != 32 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }

    long expected = 20L + 4L * ((long)K * d * 256 + (long)K * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *L = (const float *)(hd + 5);
    const float *W1 = L + (long)K * d * 256;
    const float *b1 = W1 + (long)K * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * K);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Compute DCT features: feat[c] = sum_j L[c][j][xi[j]]
        for (int c = 0; c < K; c++) feat[c] = 0.0f;
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *lj = L + ((long)j * 256 + v) * K;  // L is [K][d][256], so stride for j is 256*K, for v is K
            // Actually L layout: L[c][j][v] = L[(c*d + j)*256 + v]
            // So for fixed j,v, the K values are at L + ((j*256 + v)*K + c)
            // Let's recompute pointer correctly:
            const float *ljv = L + ((long)j * 256 + v) * K;
            for (int c = 0; c < K; c++) feat[c] += ljv[c];
        }

        // Hidden layer: hidden = relu(feat @ W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int c = 0; c < K; c++) sum += feat[c] * W1[(long)c * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // Output layer: logits = hidden @ W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```