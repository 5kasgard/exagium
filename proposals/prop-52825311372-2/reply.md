```hypothesis
tsfeat: Time-series feature extraction (raw per-position, first/second differences, global statistics) + linear classifier. The three anomaly types (spike, level shift, frequency change) produce distinct signatures in differences and summary statistics (max |diff|, zero-crossings, half-window mean diff) that per-position linear models miss. Failure if dev accuracy < 0.97 or instructions/item > 10000.
```
```python
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dequantize(bytes_arr):
    return (bytes_arr.astype(np.float32) / 255.0) * 8.0 - 4.0


def compute_features(X_bytes):
    n = X_bytes.shape[0]
    X = dequantize(X_bytes)

    feats = []

    # Raw per-position (64)
    feats.append(X)

    # First differences (63)
    diff1 = X[:, 1:] - X[:, :-1]
    feats.append(diff1)

    # Second differences (62)
    diff2 = diff1[:, 1:] - diff1[:, :-1]
    feats.append(diff2)

    # Global statistics (10)
    g = np.zeros((n, 10), dtype=np.float32)
    g[:, 0] = X.mean(axis=1)
    g[:, 1] = X.std(axis=1)
    g[:, 2] = X.min(axis=1)
    g[:, 3] = X.max(axis=1)
    g[:, 4] = (X**2).sum(axis=1)
    g[:, 5] = np.abs(diff1).max(axis=1)
    g[:, 6] = np.abs(diff2).max(axis=1)
    g[:, 7] = X[:, :32].mean(axis=1) - X[:, 32:].mean(axis=1)
    x_sign = np.sign(X)
    g[:, 8] = ((x_sign[:, 1:] * x_sign[:, :-1]) < 0).sum(axis=1)
    d1_sign = np.sign(diff1)
    g[:, 9] = ((d1_sign[:, 1:] * d1_sign[:, :-1]) < 0).sum(axis=1)
    feats.append(g)

    return np.concatenate(feats, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]

    Z = compute_features(X_bytes)
    n, k = Z.shape

    rng = np.random.default_rng(SEED)
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    Z_norm = (Z - mu) / sd

    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_norm[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    magic = 0x54464C54
    out = struct.pack("<3i", magic, k, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()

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

static inline float dequant(unsigned char b) {
    return (b / 255.0f) * 8.0f - 4.0f;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 12 || hd[0] != 0x54464C54) { fprintf(stderr, "bad weights\n"); return 3; }
    int k = hd[1], C = hd[2];
    if (C != 2 || k != 199) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12 + 4L*k + 4L*k + 4L*k*C + 4L*C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 3);
    const float *sd = mu + k;
    const float *W = sd + k;
    const float *b = W + (long)k * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * k);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if (len != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, len); return 3; }

        float raw[64];
        for (int j = 0; j < 64; j++) raw[j] = dequant(xi[j]);

        int fi = 0;
        for (int j = 0; j < 64; j++) feat[fi++] = raw[j];

        float diff1[63];
        for (int j = 0; j < 63; j++) {
            diff1[j] = raw[j+1] - raw[j];
            feat[fi++] = diff1[j];
        }
        for (int j = 0; j < 62; j++) {
            feat[fi++] = diff1[j+1] - diff1[j];
        }

        float mean = 0, minv = raw[0], maxv = raw[0], energy = 0;
        for (int j = 0; j < 64; j++) {
            mean += raw[j];
            if (raw[j] < minv) minv = raw[j];
            if (raw[j] > maxv) maxv = raw[j];
            energy += raw[j] * raw[j];
        }
        mean /= 64.0f;
        feat[fi++] = mean;

        float std = 0;
        for (int j = 0; j < 64; j++) {
            float d = raw[j] - mean;
            std += d * d;
        }
        std = sqrtf(std / 64.0f);
        feat[fi++] = std;

        feat[fi++] = minv;
        feat[fi++] = maxv;
        feat[fi++] = energy;

        float max_abs_d1 = 0, max_abs_d2 = 0;
        for (int j = 0; j < 63; j++) {
            float ad = fabsf(diff1[j]);
            if (ad > max_abs_d1) max_abs_d1 = ad;
        }
        feat[fi++] = max_abs_d1;

        for (int j = 0; j < 62; j++) {
            float d2 = diff1[j+1] - diff1[j];
            float ad = fabsf(d2);
            if (ad > max_abs_d2) max_abs_d2 = ad;
        }
        feat[fi++] = max_abs_d2;

        float mean_first = 0, mean_second = 0;
        for (int j = 0; j < 32; j++) mean_first += raw[j];
        for (int j = 32; j < 64; j++) mean_second += raw[j];
        mean_first /= 32.0f; mean_second /= 32.0f;
        feat[fi++] = mean_first - mean_second;

        int zc = 0, d1_zc = 0;
        for (int j = 1; j < 64; j++) {
            if ((raw[j] > 0) != (raw[j-1] > 0)) zc++;
        }
        feat[fi++] = (float)zc;

        for (int j = 1; j < 63; j++) {
            if ((diff1[j] > 0) != (diff1[j-1] > 0)) d1_zc++;
        }
        feat[fi++] = (float)d1_zc;

        if (fi != k) { fprintf(stderr, "feature count mismatch %d vs %d\n", fi, k); return 3; }

        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int j = 0; j < k; j++) {
            float f = (feat[j] - mu[j]) / sd[j];
            for (int c = 0; c < C; c++) {
                scores[c] += f * W[(long)j * C + c];
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```