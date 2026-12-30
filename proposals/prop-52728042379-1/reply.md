```hypothesis
Family tsfeat: hand-crafted time-series features (19 stats from dequantized 64-sample window) + logistic regression.
Why: anomalies are spike/level-shift/freq-change in sinusoids; features capture these directly (diffs, autocorr, prominence).
Failure: dev accuracy ≤ 0.9695 (label-linear) or >50k insn/item (feature calc too heavy).
```
```python
"""tsfeat: hand-crafted features + logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights: magic 0x54534654, int32 F,C,H; float32 mean[F], std[F], W[F*C], b[C] (H=0)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x54534654  # 'TSFT'
F = 19  # number of features


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dequantize(bytes_arr):
    # (x+4)/8*255 rounded -> x = byte/255*8 - 4
    return (bytes_arr.astype(np.float32) * (8.0 / 255.0) - 4.0)


def extract_features(X_bytes):
    # X_bytes: (N, 64) uint8
    N = X_bytes.shape[0]
    feats = np.zeros((N, F), dtype=np.float32)
    for n in range(N):
        x = dequantize(X_bytes[n])
        # basic stats
        sum_x = x.sum()
        sum_x2 = (x * x).sum()
        max_x = x.max()
        min_x = x.min()
        mean_x = sum_x / 64.0
        var_x = sum_x2 / 64.0 - mean_x * mean_x
        std_x = math.sqrt(max(var_x, 1e-8))

        # first differences
        dx = x[1:] - x[:-1]  # 63
        adx = np.abs(dx)
        sum_adx = adx.sum()
        sum_dx2 = (dx * dx).sum()
        max_adx = adx.max()
        mean_adx = sum_adx / 63.0
        var_dx = sum_dx2 / 63.0 - (dx.sum() / 63.0) ** 2
        std_dx = math.sqrt(max(var_dx, 1e-8))

        # second differences
        d2x = dx[1:] - dx[:-1]  # 62
        ad2x = np.abs(d2x)
        sum_ad2x = ad2x.sum()
        sum_d2x2 = (d2x * d2x).sum()
        max_ad2x = ad2x.max()
        mean_ad2x = sum_ad2x / 62.0
        var_d2x = sum_d2x2 / 62.0 - (d2x.sum() / 62.0) ** 2
        std_d2x = math.sqrt(max(var_d2x, 1e-8))

        # autocorrelations
        ac1 = (x[:-1] * x[1:]).sum() / max(sum_x2, 1e-8)
        ac2 = (x[:-2] * x[2:]).sum() / max(sum_x2, 1e-8)

        # zero crossings
        zc_x = ((x[:-1] * x[1:]) < 0).sum()
        zc_dx = ((dx[:-1] * dx[1:]) < 0).sum()

        # peaks/troughs
        peaks = ((x[1:-1] > x[:-2]) & (x[1:-1] > x[2:])).sum()
        troughs = ((x[1:-1] < x[:-2]) & (x[1:-1] < x[2:])).sum()

        # prominence ratios
        spike_prom = max_adx / (mean_adx + 1e-6)
        shift_prom = max_ad2x / (mean_ad2x + 1e-6)

        feats[n] = [
            mean_x, std_x, max_x, min_x,
            mean_adx, std_dx, max_adx,
            mean_ad2x, std_d2x, max_ad2x,
            ac1, ac2,
            zc_x / 63.0, zc_dx / 62.0,
            peaks / 62.0, troughs / 62.0,
            max_x - min_x,
            spike_prom, shift_prom
        ]
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64 and card["classes"] == 2
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    Z = extract_features(X_bytes)  # (N, F)
    # normalize on train
    mean = Z.mean(axis=0)
    std = Z.std(axis=0)
    std[std == 0] = 1.0
    Z = (Z - mean) / std
    Z = Z.astype(np.float32)

    N, F_in = Z.shape
    assert F_in == F
    C = 2

    rng = np.random.default_rng(SEED)
    # logistic regression: W[F, C], b[C]
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / N))
    for _ in range(max_epochs):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # pack weights: magic, F, C, H=0; mean[F], std[F], W[F*C], b[C]
    out = struct.pack("<4i", MAGIC, F, C, 0)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()  # row-major F*C
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* tsfeat infer: ./infer weights.bin in.rec N
 * Hand-crafted features + logistic regression. C11, libc+libm only. */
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
    if (nw < 16 || hd[0] != 0x54534654) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hd[1], C = hd[2], H = hd[3];
    if (F != 19 || C != 2 || H != 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * (F + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std  = mean + F;
    const float *W    = std + F;       // [F][C] row-major
    const float *b    = W + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // dequantize and compute features in one pass
        float xbuf[64];
        for (int j = 0; j < 64; j++) xbuf[j] = xi[j] * (8.0f / 255.0f) - 4.0f;

        float sum_x = 0, sum_x2 = 0, max_x = -1e9, min_x = 1e9;
        for (int j = 0; j < 64; j++) {
            float v = xbuf[j];
            sum_x += v; sum_x2 += v*v;
            if (v > max_x) max_x = v;
            if (v < min_x) min_x = v;
        }
        float mean_x = sum_x / 64.0f;
        float var_x = sum_x2 / 64.0f - mean_x * mean_x;
        float std_x = sqrtf(var_x > 1e-8f ? var_x : 1e-8f);

        float sum_adx = 0, sum_dx2 = 0, max_adx = 0, sum_dx = 0;
        float zc_dx = 0;
        float prev_dx = 0;
        for (int j = 0; j < 63; j++) {
            float dx = xbuf[j+1] - xbuf[j];
            float adx = fabsf(dx);
            sum_adx += adx; sum_dx2 += dx*dx; sum_dx += dx;
            if (adx > max_adx) max_adx = adx;
            if (j > 0 && dx * prev_dx < 0) zc_dx += 1;
            prev_dx = dx;
        }
        float mean_adx = sum_adx / 63.0f;
        float var_dx = sum_dx2 / 63.0f - (sum_dx / 63.0f) * (sum_dx / 63.0f);
        float std_dx = sqrtf(var_dx > 1e-8f ? var_dx : 1e-8f);

        float sum_ad2x = 0, sum_d2x2 = 0, max_ad2x = 0, sum_d2x = 0;
        float prev_d2x = 0;
        for (int j = 0; j < 62; j++) {
            float d2x = (xbuf[j+2] - xbuf[j+1]) - (xbuf[j+1] - xbuf[j]);
            float ad2x = fabsf(d2x);
            sum_ad2x += ad2x; sum_d2x2 += d2x*d2x; sum_d2x += d2x;
            if (ad2x > max_ad2x) max_ad2x = ad2x;
            prev_d2x = d2x;
        }
        float mean_ad2x = sum_ad2x / 62.0f;
        float var_d2x = sum_d2x2 / 62.0f - (sum_d2x / 62.0f) * (sum_d2x / 62.0f);
        float std_d2x = sqrtf(var_d2x > 1e-8f ? var_d2x : 1e-8f);

        // autocorr
        float ac1 = 0, ac2 = 0;
        for (int j = 0; j < 63; j++) ac1 += xbuf[j] * xbuf[j+1];
        for (int j = 0; j < 62; j++) ac2 += xbuf[j] * xbuf[j+2];
        ac1 /= (sum_x2 > 1e-8f ? sum_x2 : 1e-8f);
        ac2 /= (sum_x2 > 1e-8f ? sum_x2 : 1e-8f);

        // zero crossings x
        float zc_x = 0;
        for (int j = 0; j < 63; j++) if (xbuf[j] * xbuf[j+1] < 0) zc_x += 1;

        // peaks/troughs
        float peaks = 0, troughs = 0;
        for (int j = 1; j < 63; j++) {
            if (xbuf[j] > xbuf[j-1] && xbuf[j] > xbuf[j+1]) peaks += 1;
            if (xbuf[j] < xbuf[j-1] && xbuf[j] < xbuf[j+1]) troughs += 1;
        }

        float spike_prom = max_adx / (mean_adx + 1e-6f);
        float shift_prom = max_ad2x / (mean_ad2x + 1e-6f);

        // feature vector (19)
        float feat[19] = {
            mean_x, std_x, max_x, min_x,
            mean_adx, std_dx, max_adx,
            mean_ad2x, std_d2x, max_ad2x,
            ac1, ac2,
            zc_x / 63.0f, zc_dx / 62.0f,
            peaks / 62.0f, troughs / 62.0f,
            max_x - min_x,
            spike_prom, shift_prom
        };

        // normalize
        for (int f = 0; f < F; f++) feat[f] = (feat[f] - mean[f]) / std[f];

        // logits
        float logits[2] = {b[0], b[1]};
        for (int f = 0; f < F; f++) {
            logits[0] += feat[f] * W[f * C + 0];
            logits[1] += feat[f] * W[f * C + 1];
        }

        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```