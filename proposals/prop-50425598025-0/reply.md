```hypothesis
Family: label-haar (Haar wavelet + small MLP). The 64-sample quantized sinusoids contain anomalies at multiple time scales: spikes (high-frequency), level shifts (low-frequency), frequency changes (mid-frequency). Haar wavelet transform decorrelates the signal into 64 multi-scale coefficients where each anomaly type concentrates energy in distinct subbands. A tiny MLP (32 ReLU units) on these coefficients should capture these patterns more efficiently than per-position linear models, beating label-linear on dev accuracy with comparable CPU cost (≈2k FLOPs/item). Failure mode: if quantization noise smears wavelet coefficients too much, accuracy matches or falls below label-linear.
```
```python
"""label-haar: Haar wavelet features + 1-hidden-layer MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), stdlib+numpy only, single thread.
Weights format (little-endian):
  magic(0x48414152)=uint32, d=uint32(64), H=uint32, C=uint32(2)
  if H>0: W1[float32, d*H], b1[float32, H], W2[float32, H*C], b2[float32, C]
  else:   W1[float32, d*C], b1[float32, C]"""
import json, math, struct, sys

import numpy as np

H = 32
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def haar_transform(x):
    """In-place Haar wavelet transform on last dimension (length power of 2).
    x: [..., 64] float32/float64 -> returns same shape with wavelet coeffs."""
    n = x.shape[-1]
    assert (n & (n - 1)) == 0, "length must be power of 2"
    y = x.copy()
    length = n
    while length > 1:
        half = length // 2
        even = y[..., :length:2]
        odd = y[..., 1:length:2]
        y[..., :half] = (even + odd) * 0.7071067811865475  # 1/sqrt(2)
        y[..., half:length] = (even - odd) * 0.7071067811865475
        length = half
    return y


def main():
    card = json.load(open(sys.argv[1]))
    # read train.in (64 bytes per record)
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X_bytes.shape
    assert d == 64

    # dequantize: (byte/255)*8 - 4  (inverse of (x+4)/8*255 clipped)
    X = (X_bytes.astype(np.float32) / 255.0 * 8.0 - 4.0)

    # Haar wavelet transform
    Z = haar_transform(X).astype(np.float32)  # [n, 64]

    rng = np.random.default_rng(SEED)
    if H:
        # Xavier init
        W1 = (rng.uniform(-1, 1, (d, H)) * math.sqrt(6.0 / d)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [W1, b1, W2, b2]
    else:
        W1 = np.zeros((d, C), np.float32)
        b1 = np.zeros(C, np.float32)
        params = [W1, b1]

    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]

            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)

            if H:
                a = z @ W1 + b1
                h = np.maximum(a, 0)
                g = sg(h @ W2 + b2)
                gh = (g @ W2.T) * (a > 0)
                grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            else:
                g = sg(z @ W1 + b1)
                grads = [z.T @ g + L2 * W1, g.sum(0)]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9
                m += 0.1 * gr
                v *= 0.999
                v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # write weights.bin
    magic = 0x48414152  # 'HAAR'
    out = struct.pack("<4I", magic, d, H, C)
    if H:
        out += params[0].astype("<f4").tobytes()  # W1 [d, H]
        out += params[1].astype("<f4").tobytes()  # b1 [H]
        out += params[2].astype("<f4").tobytes()  # W2 [H, C]
        out += params[3].astype("<f4").tobytes()  # b2 [C]
    else:
        out += params[0].astype("<f4").tobytes()  # W1 [d, C]
        out += params[1].astype("<f4").tobytes()  # b1 [C]
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-haar inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (quantized sinusoid samples).
 * Process: dequantize -> Haar wavelet -> 1-hidden-layer MLP (ReLU) -> argmax class.
 * Weights format (little-endian):
 *   uint32 magic=0x48414152, d=64, H, C=2
 *   if H>0: float32 W1[d*H], b1[H], W2[H*C], b2[C]
 *   else:   float32 W1[d*C], b1[C] */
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
    uint32_t k = buf[*pos] | (buf[*pos + 1] << 8) | (buf[*pos + 2] << 16) | ((uint32_t)buf[*pos + 3] << 24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

/* In-place Haar wavelet transform on 64 floats (length power of 2).
 * Forward transform (same as inverse up to scaling). */
static void haar64(float *x) {
    int len = 64;
    float tmp[64];
    while (len > 1) {
        int half = len >> 1;
        for (int i = 0; i < half; i++) {
            float even = x[2*i];
            float odd  = x[2*i + 1];
            tmp[i]         = (even + odd) * 0.7071067811865475f;  // 1/sqrt(2)
            tmp[half + i]  = (even - odd) * 0.7071067811865475f;
        }
        memcpy(x, tmp, len * sizeof(float));
        len = half;
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x48414152) { fprintf(stderr, "bad weights magic\n"); return 3; }
    uint32_t d = hd[1], H = hd[2], C = hd[3];
    if (d != 64 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }

    size_t expected = 16;
    if (H) expected += 4ULL * (d * H + H + H * C + C);
    else   expected += 4ULL * (d * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W1 = (const float *)(hd + 4);
    const float *b1 = W1 + (size_t)d * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (size_t)H * C;
    if (!H) { W2 = NULL; b2 = NULL; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *wave = malloc(64 * sizeof(float));
    float *hidden = H ? malloc(H * sizeof(float)) : NULL;
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != d) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, d); return 3; }

        // dequantize: (byte/255)*8 - 4
        for (int j = 0; j < 64; j++) {
            wave[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;
        }

        // Haar transform
        haar64(wave);

        if (H) {
            // hidden = ReLU(wave @ W1 + b1)
            for (int h = 0; h < H; h++) {
                float sum = b1[h];
                for (int j = 0; j < 64; j++) sum += wave[j] * W1[j * H + h];
                hidden[h] = sum > 0.0f ? sum : 0.0f;
            }
            // scores = hidden @ W2 + b2
            for (int c = 0; c < C; c++) {
                float sum = b2[c];
                for (int h = 0; h < H; h++) sum += hidden[h] * W2[h * C + c];
                scores[c] = sum;
            }
        } else {
            // scores = wave @ W1 + b1  (W1 is [64,2], b1 is [2])
            for (int c = 0; c < C; c++) {
                float sum = b1[c];
                for (int j = 0; j < 64; j++) sum += wave[j] * W1[j * C + c];
                scores[c] = sum;
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```