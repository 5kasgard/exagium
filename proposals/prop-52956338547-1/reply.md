```hypothesis
Family: label-dctmlp (DCT features + 1-hidden-layer MLP). The anomalies are spike, level shift, or frequency change in a noisy sinusoid. DCT concentrates sinusoidal energy into few coefficients: frequency changes move energy across AC coefficients, level shifts affect DC, spikes spread broadband. A small MLP (16 hidden units) on the first 16 DCT coefficients captures these patterns non-linearly. This should beat the linear baseline (0.9695) because linear models on raw bytes cannot isolate frequency changes. Failure: dev accuracy ≤ 0.9695 or inference cost > 51793 instructions/item.
```

```python
import json, math, struct, sys
import numpy as np

K = 16          # number of DCT coefficients to keep
H = 16          # hidden layer size
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def dct_matrix(K, N):
    """Orthonormal DCT-II matrix of shape (K, N)."""
    n = np.arange(N, dtype=np.float32)
    k = np.arange(K, dtype=np.float32).reshape(-1, 1)
    M = np.cos(np.pi / N * (n + 0.5) * k)
    M[0] *= np.sqrt(1.0 / N)
    M[1:] *= np.sqrt(2.0 / N)
    return M.astype(np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]

    # Dequantize: (x+4)/8*255 = byte  ->  x = byte/255*8 - 4
    scale = 8.0 / 255.0
    shift = -4.0
    X = X_bytes.astype(np.float32) * scale + shift   # (n, 64)

    # DCT features
    D = dct_matrix(K, d)                 # (K, 64)
    X_dct = X @ D.T                      # (n, K)

    # Normalize per coefficient
    mean = X_dct.mean(axis=0)
    std = X_dct.std(axis=0)
    std[std == 0] = 1.0
    X_norm = (X_dct - mean) / std        # (n, K)

    n, k = X_norm.shape
    rng = np.random.default_rng(SEED)

    # MLP initialization (Xavier uniform)
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x, yy = X_norm[idx], y[idx]

            # Forward
            a = x @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2

            # Softmax gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = probs / len(yy)

            # Backward
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(0)
            gh = g @ W2.T
            gh[a <= 0] = 0
            grad_W1 = x.T @ gh + L2 * W1
            grad_b1 = gh.sum(0)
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
    # Magic: 0x44435431 ("DCT1")
    # int32: magic, K, H, C, d
    # float32: D[K*d], mean[K], std[K], W1[K*H], b1[H], W2[H*C], b2[C]
    out = struct.pack("<5i", 0x44435431, K, H, C, d)
    out += D.astype("<f4").tobytes()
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
/* label-dctmlp inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1). */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x44435431) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int K = hd[1], H = hd[2], C = hd[3], d = hd[4];
    if (d != 64 || K != 16 || H != 16 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }

    /* Expected weight size: 5*4 + 4*(K*d + K + K + K*H + H + H*C + C) */
    long expected = 20 + 4L * ((long)K*d + K + K + (long)K*H + H + (long)H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 5);
    const float *D = ptr; ptr += K * d;
    const float *mean = ptr; ptr += K;
    const float *std = ptr; ptr += K;
    const float *W1 = ptr; ptr += K * H;
    const float *b1 = ptr; ptr += H;
    const float *W2 = ptr; ptr += H * C;
    const float *b2 = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *dct = (float *)malloc(K * sizeof(float));
    float *hidden = (float *)malloc(H * sizeof(float));
    float *output = (float *)malloc(C * sizeof(float));
    const float scale = 8.0f / 255.0f;
    const float shift = -4.0f;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *rec = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* Dequantize and compute DCT: dct = D * (byte*scale + shift) */
        for (int kk = 0; kk < K; kk++) {
            float sum = 0.0f;
            const float *Drow = D + kk * d;
            for (int j = 0; j < d; j++) {
                float val = rec[j] * scale + shift;
                sum += val * Drow[j];
            }
            dct[kk] = (sum - mean[kk]) / std[kk];
        }

        /* Hidden layer: ReLU(dct * W1 + b1) */
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int kk = 0; kk < K; kk++) sum += dct[kk] * W1[kk * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        /* Output layer */
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[h * C + c];
            output[c] = sum;
        }

        /* Argmax */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (output[c] > output[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```