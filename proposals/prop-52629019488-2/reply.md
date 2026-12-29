```hypothesis
Family: label-dct-mlp16. Compute the first 32 DCT-II coefficients of each 64-sample window (bytes centered to [-1,1]), then train a 16-unit ReLU MLP. The DCT basis matches the noisy-sinusoid generative process, making frequency-change anomalies linearly separable in coefficient space, while spikes and level shifts produce distinctive high-energy coefficients. Per-byte linear models cannot capture these phase relationships. If dev accuracy does not exceed label-linear by >1%, the DCT features are insufficient for the spike/level-shift anomalies.
```
```python
import json, math, struct, sys
import numpy as np

K = 32
H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def dct_matrix(K, N):
    n = np.arange(N)
    k = np.arange(K).reshape(-1, 1)
    return np.cos(np.pi / N * (n + 0.5) * k).astype(np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64
    C = card["classes"]
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]
    X = (X_bytes.astype(np.float32) - 127.5) / 127.5
    DCT = dct_matrix(K, 64)
    Z = X @ DCT.T
    rng = np.random.default_rng(SEED)
    if H:
        W1 = (rng.uniform(-1, 1, (K, H)) * math.sqrt(6.0 / K)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [W1, b1, W2, b2]
    else:
        W1 = np.zeros((K, C), np.float32)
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
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    magic = 0x44435431
    out = struct.pack("<4i", magic, K, H, C)
    for p in params:
        out += p.astype("<f4").tobytes()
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

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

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
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x44435431) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int K = hd[1], H = hd[2], C = hd[3];
    if (K != 32 || C != 2 || H != 16) { fprintf(stderr, "unexpected K/H/C: %d %d %d\n", K, H, C); return 3; }
    long expected = 16 + 4L * (K * H + H + H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld != %ld\n", nw, expected); return 3; }
    float *W1 = (float *)(hd + 4);
    float *b1 = W1 + K * H;
    float *W2 = b1 + H;
    float *b2 = W2 + H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float dct[32][64];
    for (int k = 0; k < K; k++) {
        for (int n = 0; n < 64; n++) {
            dct[k][n] = (float)cos(M_PI / 64.0 * (n + 0.5) * k);
        }
    }

    float *dct_coeff = (float *)malloc(K * sizeof(float));
    float *hidden = (float *)malloc(H * sizeof(float));
    float *output = (float *)malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        float centered[64];
        for (int n = 0; n < 64; n++) {
            centered[n] = (xi[n] - 127.5f) / 127.5f;
        }
        for (int kk = 0; kk < K; kk++) {
            float sum = 0.0f;
            for (int n = 0; n < 64; n++) {
                sum += centered[n] * dct[kk][n];
            }
            dct_coeff[kk] = sum;
        }
        for (int h = 0; h < H; h++) hidden[h] = b1[h];
        for (int kk = 0; kk < K; kk++) {
            float val = dct_coeff[kk];
            for (int h = 0; h < H; h++) {
                hidden[h] += val * W1[kk * H + h];
            }
        }
        for (int h = 0; h < H; h++) if (hidden[h] < 0) hidden[h] = 0.0f;
        for (int c = 0; c < C; c++) output[c] = b2[c];
        for (int h = 0; h < H; h++) {
            float hv = hidden[h];
            for (int c = 0; c < C; c++) {
                output[c] += hv * W2[h * C + c];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (output[c] > output[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(dct_coeff);
    free(hidden);
    free(output);
    return 0;
}
```