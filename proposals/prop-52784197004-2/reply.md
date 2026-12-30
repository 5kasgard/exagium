```hypothesis
Family: anomlp – a tiny MLP on the first 16 DCT-II coefficients of the 64-sample window.
Why: the signal is a noisy sinusoid; its energy concentrates in a few low-frequency DCT bins.
Anomalies (spike, level shift, frequency change) perturb these coefficients detectably.
A 16→32→2 MLP with ReLU is fast (≈2k multiply-adds) and expressive enough to separate the classes.
Failure mode: if dev accuracy ≤ 0.9695 (label-linear) or instructions/item ≥ 51793 (current best).
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
K, H, C = 16, 32, 2          # DCT coefficients kept, hidden size, classes
MAGIC = 0x414E4F4D           # "ANOM"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def build_dct_matrix(k, n):
    """Orthonormal DCT-II matrix (k x n) as float32."""
    mat = np.zeros((k, n), dtype=np.float32)
    for i in range(k):
        scale = math.sqrt(1.0 / n) if i == 0 else math.sqrt(2.0 / n)
        for j in range(n):
            mat[i, j] = scale * math.cos(math.pi / n * (j + 0.5) * i)
    return mat

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64 and card["classes"] == 2
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    # Convert quantized bytes back to approximate float signal in [-4, 4]
    X = (X_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0

    # Fixed DCT feature extractor
    DCT = build_dct_matrix(K, 64)                 # (K, 64)
    Z = X @ DCT.T                                  # (N, K)

    # Standardize features on training set (mean=0, std=1 per coefficient)
    mu = Z.mean(axis=0, keepdims=True)
    sd = Z.std(axis=0, keepdims=True) + 1e-6
    Z = (Z - mu) / sd

    n, d = Z.shape
    rng = np.random.default_rng(SEED)

    # MLP: d -> H -> C
    W1 = (rng.uniform(-1, 1, (d, H)) * math.sqrt(6.0 / d)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, labels):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(labels)), labels] -= 1.0
        return (probs / len(labels)).astype(np.float32)

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            h = np.maximum(z @ W1 + b1, 0.0)
            logits = h @ W2 + b2
            g = softmax_grad(logits, yy)
            gh = (g @ W2.T) * (h > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights.bin: magic, K, H, C, DCT[K*64], mu[K], sd[K], W1[d*H], b1[H], W2[H*C], b2[C]
    # Note: we store mu and sd to standardize in infer.c exactly the same way.
    out = struct.pack("<4i", MAGIC, K, H, C)
    out += DCT.astype("<f4").tobytes()
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x414E4F4D) { fprintf(stderr, "bad magic\n"); return 3; }
    int K = hd[1], H = hd[2], C = hd[3];
    if (K != 16 || H != 32 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *DCT = p; p += K * 64;
    const float *mu  = p; p += K;
    const float *sd  = p; p += K;
    const float *W1  = p; p += K * H;
    const float *b1  = p; p += H;
    const float *W2  = p; p += H * C;
    const float *b2  = p; p += C;

    size_t expected = 16 + 4 * (K * 64 + K + K + K * H + H + H * C + C);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(K * sizeof(float));
    float *hidden = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Dequantize to [-4,4]
        float in[64];
        for (int j = 0; j < 64; j++) in[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;

        // DCT features
        for (int r = 0; r < K; r++) {
            float sum = 0.0f;
            for (int c = 0; c < 64; c++) sum += in[c] * DCT[r * 64 + c];
            feat[r] = (sum - mu[r]) / sd[r];
        }

        // Hidden layer: ReLU(feat @ W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int d = 0; d < K; d++) sum += feat[d] * W1[d * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // Output layer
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
    return 0;
}
```