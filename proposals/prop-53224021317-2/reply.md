```hypothesis
Family: label-statlog. Uses 10 hand-crafted statistical features per 64-byte window (mean, std, max, min, range, mean absolute 1st/2nd differences, high/low byte counts, lag-1 autocorrelation) followed by L2-regularized logistic regression. Anomalies (spikes, level shifts, frequency changes) strongly affect these global statistics, so a linear model on them should match or beat label-linear's per-byte linear model at a fraction of the inference cost (10 features vs 64×256). Failure would indicate that anomaly detection requires finer-grained temporal patterns not captured by these aggregates.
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


def compute_features(X):  # X: (n, 64) uint8
    n, d = X.shape
    assert d == 64
    f = np.zeros((n, 10), dtype=np.float32)
    Xf = X.astype(np.float32)
    f[:, 0] = Xf.mean(axis=1)
    f[:, 1] = Xf.std(axis=1)
    f[:, 2] = Xf.max(axis=1)
    f[:, 3] = Xf.min(axis=1)
    f[:, 4] = f[:, 2] - f[:, 3]
    diff1 = np.abs(Xf[:, 1:] - Xf[:, :-1])
    f[:, 5] = diff1.mean(axis=1)
    diff2 = np.abs(Xf[:, 2:] - 2 * Xf[:, 1:-1] + Xf[:, :-2])
    f[:, 6] = diff2.mean(axis=1)
    f[:, 7] = (Xf > 200).sum(axis=1)
    f[:, 8] = (Xf < 55).sum(axis=1)
    mean_all = Xf.mean(axis=1, keepdims=True)
    x1 = Xf[:, 1:]
    x0 = Xf[:, :-1]
    num = ((x1 - mean_all) * (x0 - mean_all)).sum(axis=1)
    den = ((Xf - mean_all) ** 2).sum(axis=1)
    f[:, 9] = num / (den + 1e-8)
    return f


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = compute_features(X)
    n, d_feat = F.shape
    mean = F.mean(axis=0)
    std = F.std(axis=0)
    std[std == 0] = 1.0
    Z = (F - mean) / std
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (d_feat, C)) * math.sqrt(6.0 / d_feat)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            scores = z @ W + b
            g = softmax_grad(scores, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            t += 1
            for i, (p, gr) in enumerate(zip(params, [grad_W, grad_b])):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    magic = 0x53544C47  # "STLG"
    out = struct.pack("<3i", magic, d_feat, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 12 || hd[0] != 0x53544C47) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }
    long expected = 12 + 4L * F * 2 + 4L * F * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    float *mean = (float *)(hd + 3);
    float *std = mean + F;
    float *W = std + F;
    float *b = W + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *features = malloc(sizeof(float) * F);
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];
        float sum = 0.0f;
        for (int j = 0; j < 64; j++) sum += xf[j];
        float mean_x = sum / 64.0f;
        features[0] = mean_x;
        float var = 0.0f;
        for (int j = 0; j < 64; j++) { float d = xf[j] - mean_x; var += d * d; }
        features[1] = sqrtf(var / 64.0f);
        float maxv = xf[0], minv = xf[0];
        for (int j = 1; j < 64; j++) {
            if (xf[j] > maxv) maxv = xf[j];
            if (xf[j] < minv) minv = xf[j];
        }
        features[2] = maxv;
        features[3] = minv;
        features[4] = maxv - minv;
        float sum_diff1 = 0.0f;
        for (int j = 1; j < 64; j++) sum_diff1 += fabsf(xf[j] - xf[j - 1]);
        features[5] = sum_diff1 / 63.0f;
        float sum_diff2 = 0.0f;
        for (int j = 2; j < 64; j++) sum_diff2 += fabsf(xf[j] - 2.0f * xf[j - 1] + xf[j - 2]);
        features[6] = sum_diff2 / 62.0f;
        int cnt_high = 0, cnt_low = 0;
        for (int j = 0; j < 64; j++) {
            if (xi[j] > 200) cnt_high++;
            if (xi[j] < 55) cnt_low++;
        }
        features[7] = (float)cnt_high;
        features[8] = (float)cnt_low;
        float num = 0.0f, den = 0.0f;
        for (int j = 0; j < 64; j++) {
            float d = xf[j] - mean_x;
            den += d * d;
            if (j > 0) num += d * (xf[j - 1] - mean_x);
        }
        features[9] = num / (den + 1e-8f);
        for (int f = 0; f < F; f++) features[f] = (features[f] - mean[f]) / std[f];
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int f = 0; f < F; f++) {
            float feat = features[f];
            for (int c = 0; c < C; c++) scores[c] += feat * W[(long)f * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```