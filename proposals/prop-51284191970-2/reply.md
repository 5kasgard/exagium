```hypothesis
The anomaly types (spike, level shift, frequency change) create distinct signatures in first differences, half-window means, and local variance of derivatives. A linear model on three handcrafted features (max |diff1|, |mean_half2 - mean_half1|, |var_diff1_first - var_diff1_second|) captures these with near-zero CPU cost, beating label-linear's per-byte logistic regression on accuracy and speed.
```
```python
import json, struct, sys
import numpy as np

SEED = 1
LR = 0.1
L2 = 1e-4
EPOCHS = 2000

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def extract_features(X_bytes):
    n = X_bytes.shape[0]
    X = X_bytes.astype(np.float32) * (8.0/255.0) - 4.0
    diff1 = X[:, 1:] - X[:, :-1]
    f1 = np.max(np.abs(diff1), axis=1)
    half = 32
    mean1 = np.mean(X[:, :half], axis=1)
    mean2 = np.mean(X[:, half:], axis=1)
    f2 = np.abs(mean2 - mean1)
    var1 = np.var(diff1[:, :31], axis=1)
    var2 = np.var(diff1[:, 31:], axis=1)
    f3 = np.abs(var1 - var2)
    return np.column_stack([f1, f2, f3])

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float32)
    F = extract_features(X_bytes)
    n, nfeat = F.shape
    assert nfeat == 3
    F = np.column_stack([np.ones(n, dtype=np.float32), F])
    rng = np.random.default_rng(SEED)
    w = rng.normal(0, 0.01, size=4).astype(np.float32)
    for _ in range(EPOCHS):
        logits = F @ w
        p = 1.0 / (1.0 + np.exp(-logits))
        grad = F.T @ (p - y) / n + L2 * w
        w -= LR * grad
    magic = 0x414E4F4D
    out = struct.pack("<ii", magic, nfeat) + w.astype("<f4").tobytes()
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
    if (nw != 24) { fprintf(stderr, "bad weights size %ld\n", nw); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x414E4F4D || hd[1] != 3) { fprintf(stderr, "bad weights header\n"); return 3; }
    float *w = (float *)(wb + 8);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        float vals[64];
        for (int j = 0; j < 64; j++) vals[j] = xi[j] * (8.0f / 255.0f) - 4.0f;
        float f1 = 0.0f;
        for (int j = 1; j < 64; j++) {
            float d = fabsf(vals[j] - vals[j-1]);
            if (d > f1) f1 = d;
        }
        float sum1 = 0.0f, sum2 = 0.0f;
        for (int j = 0; j < 32; j++) sum1 += vals[j];
        for (int j = 32; j < 64; j++) sum2 += vals[j];
        float f2 = fabsf(sum2/32.0f - sum1/32.0f);
        float diff1[63];
        for (int j = 1; j < 64; j++) diff1[j-1] = vals[j] - vals[j-1];
        float mean1 = 0.0f, mean2 = 0.0f;
        for (int j = 0; j < 31; j++) mean1 += diff1[j];
        mean1 /= 31.0f;
        for (int j = 31; j < 63; j++) mean2 += diff1[j];
        mean2 /= 32.0f;
        float var1 = 0.0f, var2 = 0.0f;
        for (int j = 0; j < 31; j++) { float d = diff1[j] - mean1; var1 += d*d; }
        var1 /= 31.0f;
        for (int j = 31; j < 63; j++) { float d = diff1[j] - mean2; var2 += d*d; }
        var2 /= 32.0f;
        float f3 = fabsf(var1 - var2);
        float logit = w[0] + w[1]*f1 + w[2]*f2 + w[3]*f3;
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```