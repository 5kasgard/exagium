```hypothesis
Family: label-wavelet. Anomalies (spike, level shift, frequency change) produce sparse, scale-localized signatures in the Haar wavelet domain. A linear classifier on standardized wavelet coefficients isolates these with 384 adds/subs + 64 muls per item (no table lookups), yielding a tiny 780-byte model. If dev accuracy does not exceed label-linear, the raw byte linear model already captures the anomaly patterns or quantization destroys wavelet discriminativity.
```
```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def haar_transform(x):  # x: (n, 64) float32
    n, d = x.shape
    out = x.copy()
    tmp = np.empty_like(out)
    length = d
    while length > 1:
        half = length // 2
        for i in range(half):
            a = out[:, 2*i]
            b = out[:, 2*i+1]
            tmp[:, i] = a + b
            tmp[:, i + half] = a - b
        out[:, :length] = tmp[:, :length]
        length = half
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    assert X.shape[1] == 64

    Xc = X.astype(np.float32) - 128.0
    coeffs = haar_transform(Xc)

    mean = coeffs.mean(axis=0)
    std = coeffs.std(axis=0)
    std[std < 1e-6] = 1.0
    inv_std = 1.0 / std
    Z = (coeffs - mean) * inv_std

    n, d = Z.shape
    rng = np.random.default_rng(SEED)
    w = np.zeros(d, np.float32)
    b = np.float32(0.0)
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_b, v_b = np.float32(0.0), np.float32(0.0)
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ w + b
            p = 1.0 / (1.0 + np.exp(-logits))
            grad = p - yy
            gw = (z.T @ grad).astype(np.float32) / len(yy) + L2 * w
            gb = grad.mean().astype(np.float32)
            t += 1
            beta1, beta2 = 0.9, 0.999
            m_w = beta1 * m_w + (1 - beta1) * gw
            v_w = beta2 * v_w + (1 - beta2) * (gw * gw)
            m_b = beta1 * m_b + (1 - beta1) * gb
            v_b = beta2 * v_b + (1 - beta2) * (gb * gb)
            m_w_hat = m_w / (1 - beta1**t)
            v_w_hat = v_w / (1 - beta2**t)
            m_b_hat = m_b / (1 - beta1**t)
            v_b_hat = v_b / (1 - beta2**t)
            w -= LR * m_w_hat / (np.sqrt(v_w_hat) + 1e-8)
            b -= LR * m_b_hat / (np.sqrt(v_b_hat) + 1e-8)

    out = struct.pack("<Ii", 0x57415645, 64)
    out += mean.astype("<f4").tobytes()
    out += inv_std.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += struct.pack("<f", b)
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f);
    fwrite(r, 1, k, f);
}

static void haar(float *x) {
    float tmp[64];
    memcpy(tmp, x, 64 * sizeof(float));
    for (int len = 64; len > 1; len >>= 1) {
        int half = len >> 1;
        for (int i = 0; i < half; i++) {
            float a = tmp[2*i];
            float b = tmp[2*i+1];
            x[i] = a + b;
            x[i + half] = a - b;
        }
        memcpy(tmp, x, len * sizeof(float));
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw != 780 || hd[0] != 0x57415645 || hd[1] != 64) { fprintf(stderr, "bad weights\n"); return 3; }
    const float *mean = (const float*)(hd + 2);
    const float *inv_std = mean + 64;
    const float *weight = inv_std + 64;
    float bias = weight[64];

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float buf[64];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        for (int j = 0; j < 64; j++) buf[j] = (float)xi[j] - 128.0f;
        haar(buf);
        float score = bias;
        for (int j = 0; j < 64; j++) score += (buf[j] - mean[j]) * inv_std[j] * weight[j];
        unsigned char cls = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```