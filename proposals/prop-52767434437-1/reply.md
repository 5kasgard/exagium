```hypothesis
Family label-tsfeat: logistic regression on 16 hand-crafted time-series features (mean, std, range, half-window mean diff, max/mean abs diff, zero-crossing rate, lag-1/2 autocorrelation, min/max/median/quartiles, IQR, skewness) computed from dequantized bytes. Captures spike, level-shift, and frequency-change signatures with 4x fewer features than label-linear (16 vs 64), so higher accuracy at lower CPU cost. Failure: if anomalies require per-sample precision not captured by aggregate statistics.
```
```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
N_FEAT = 16
MAGIC = 0x54534654  # 'TSFT'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def dequantize(bytes_arr):
    return (bytes_arr.astype(np.float32) / 255.0 * 8.0 - 4.0)

def extract_features(x):
    n = x.shape[0]
    feats = np.zeros((n, N_FEAT), dtype=np.float32)
    feats[:, 0] = x.mean(axis=1)
    feats[:, 1] = x.std(axis=1)
    feats[:, 2] = x.min(axis=1)
    feats[:, 3] = x.max(axis=1)
    feats[:, 4] = feats[:, 3] - feats[:, 2]
    feats[:, 5] = x[:, :32].mean(axis=1) - x[:, 32:].mean(axis=1)
    diff = np.diff(x, axis=1)
    feats[:, 6] = np.abs(diff).max(axis=1)
    feats[:, 7] = np.abs(diff).mean(axis=1)
    xc = x - x.mean(axis=1, keepdims=True)
    zc = ((xc[:, :-1] * xc[:, 1:]) < 0).sum(axis=1).astype(np.float32) / 63.0
    feats[:, 8] = zc
    xm = x - x.mean(axis=1, keepdims=True)
    num = (xm[:, :-1] * xm[:, 1:]).sum(axis=1)
    den = (xm * xm).sum(axis=1)
    feats[:, 9] = np.where(den > 0, num / den, 0.0)
    num2 = (xm[:, :-2] * xm[:, 2:]).sum(axis=1)
    feats[:, 10] = np.where(den > 0, num2 / den, 0.0)
    sorted_x = np.sort(x, axis=1)
    feats[:, 11] = sorted_x[:, 32]
    feats[:, 12] = sorted_x[:, 16]
    feats[:, 13] = sorted_x[:, 48]
    feats[:, 14] = feats[:, 13] - feats[:, 12]
    std = feats[:, 1]
    mu = feats[:, 0]
    m3 = ((x - mu[:, None]) ** 3).mean(axis=1)
    feats[:, 15] = np.where(std > 0, m3 / (std ** 3), 0.0)
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2
    X_deq = dequantize(X_bytes)
    Z = extract_features(X_deq).astype(np.float32)
    n, k = Z.shape
    assert k == N_FEAT
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<3i", MAGIC, N_FEAT, C)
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

static void extract_features(const unsigned char *bytes, float *feats) {
    float x[64];
    for (int i = 0; i < 64; i++) {
        x[i] = bytes[i] * (8.0f / 255.0f) - 4.0f;
    }
    float sum = 0.0f;
    for (int i = 0; i < 64; i++) sum += x[i];
    float mean = sum / 64.0f;
    feats[0] = mean;
    float var = 0.0f;
    for (int i = 0; i < 64; i++) {
        float d = x[i] - mean;
        var += d * d;
    }
    var /= 64.0f;
    float std = sqrtf(var);
    feats[1] = std;
    float minv = x[0], maxv = x[0];
    for (int i = 1; i < 64; i++) {
        if (x[i] < minv) minv = x[i];
        if (x[i] > maxv) maxv = x[i];
    }
    feats[2] = minv;
    feats[3] = maxv;
    feats[4] = maxv - minv;
    float sum1 = 0.0f, sum2 = 0.0f;
    for (int i = 0; i < 32; i++) sum1 += x[i];
    for (int i = 32; i < 64; i++) sum2 += x[i];
    feats[5] = sum1 / 32.0f - sum2 / 32.0f;
    float max_abs_diff = 0.0f, sum_abs_diff = 0.0f;
    for (int i = 0; i < 63; i++) {
        float d = fabsf(x[i+1] - x[i]);
        if (d > max_abs_diff) max_abs_diff = d;
        sum_abs_diff += d;
    }
    feats[6] = max_abs_diff;
    feats[7] = sum_abs_diff / 63.0f;
    int zc = 0;
    for (int i = 0; i < 63; i++) {
        float a = x[i] - mean;
        float b = x[i+1] - mean;
        if (a * b < 0) zc++;
    }
    feats[8] = zc / 63.0f;
    float num1 = 0.0f, num2 = 0.0f, den = 0.0f;
    for (int i = 0; i < 64; i++) {
        float xm = x[i] - mean;
        den += xm * xm;
    }
    for (int i = 0; i < 63; i++) {
        float xm1 = x[i] - mean;
        float xm2 = x[i+1] - mean;
        num1 += xm1 * xm2;
    }
    for (int i = 0; i < 62; i++) {
        float xm1 = x[i] - mean;
        float xm2 = x[i+2] - mean;
        num2 += xm1 * xm2;
    }
    feats[9] = (den > 0) ? num1 / den : 0.0f;
    feats[10] = (den > 0) ? num2 / den : 0.0f;
    float sorted[64];
    memcpy(sorted, x, 64 * sizeof(float));
    for (int i = 1; i < 64; i++) {
        float key = sorted[i];
        int j = i - 1;
        while (j >= 0 && sorted[j] > key) {
            sorted[j+1] = sorted[j];
            j--;
        }
        sorted[j+1] = key;
    }
    feats[11] = sorted[32];
    feats[12] = sorted[16];
    feats[13] = sorted[48];
    feats[14] = feats[13] - feats[12];
    float m3 = 0.0f;
    for (int i = 0; i < 64; i++) {
        float d = x[i] - mean;
        m3 += d * d * d;
    }
    m3 /= 64.0f;
    feats[15] = (std > 0) ? m3 / (std * std * std) : 0.0f;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x54534654) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_feat = hd[1], n_class = hd[2];
    if (n_feat != 16 || n_class != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12 + 4L * (n_feat * n_class + n_class);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    float *W = (float *)(wb + 12);
    float *b = W + n_feat * n_class;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feats[16];
    float scores[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        extract_features(xi, feats);
        for (int c = 0; c < n_class; c++) {
            float s = b[c];
            for (int f = 0; f < n_feat; f++) {
                s += feats[f] * W[f * n_class + c];
            }
            scores[c] = s;
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```