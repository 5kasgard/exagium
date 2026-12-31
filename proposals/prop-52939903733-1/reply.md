```hypothesis
The anomaly-stat family computes 10 temporal statistics per 64-sample window (mean, variance, mean/max abs 1st & 2nd differences, zero-crossing rate of 1st diff, lag-1/2/3 autocorrelations) and classifies with a 2-layer MLP (24 ReLU units). This captures the three anomaly signatures in sinusoidal signals: spikes produce large difference outliers, level shifts alter autocorrelation structure, frequency changes modify zero-crossing rates and difference patterns—all invisible to per-byte models. If dev accuracy ≤ label-linear (~0.97), the statistics are insufficient or anomalies don't manifest as expected.
```
```python
import json, math, struct, sys

import numpy as np

H = 24
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
F = 10  # number of features


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):
    """X: (n, 64) uint8 -> (n, 10) float32 features"""
    n = X.shape[0]
    # convert to centered float: byte - 127.5
    x = X.astype(np.float32) - 127.5
    feats = np.zeros((n, F), dtype=np.float32)

    # 1: mean
    feats[:, 0] = x.mean(axis=1)
    # 2: variance (second moment around mean)
    feats[:, 1] = ((x - feats[:, 0:1]) ** 2).mean(axis=1)

    # first differences: 63 values
    d = x[:, 1:] - x[:, :-1]
    ad = np.abs(d)
    # 3: mean abs first diff
    feats[:, 2] = ad.mean(axis=1)
    # 4: max abs first diff
    feats[:, 3] = ad.max(axis=1)

    # second differences: 62 values
    dd = d[:, 1:] - d[:, :-1]
    add = np.abs(dd)
    # 5: mean abs second diff
    feats[:, 4] = add.mean(axis=1)
    # 6: max abs second diff
    feats[:, 5] = add.max(axis=1)

    # 7: zero crossing rate of first diff
    # sign change: d[i] * d[i-1] < 0
    zc = ((d[:, 1:] * d[:, :-1]) < 0).sum(axis=1)
    feats[:, 6] = zc / 62.0

    # 8: lag-1 autocorrelation (normalized by variance)
    # sum(x[i]*x[i-1]) / sum(x^2) approximately
    ac1 = (x[:, 1:] * x[:, :-1]).sum(axis=1)
    feats[:, 7] = ac1 / (x * x).sum(axis=1).clip(min=1e-6)

    # 9: lag-2 autocorrelation
    ac2 = (x[:, 2:] * x[:, :-2]).sum(axis=1)
    feats[:, 8] = ac2 / (x * x).sum(axis=1).clip(min=1e-6)

    # 10: lag-3 autocorrelation
    ac3 = (x[:, 3:] * x[:, :-3]).sum(axis=1)
    feats[:, 9] = ac3 / (x * x).sum(axis=1).clip(min=1e-6)

    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]

    Z = extract_features(X_bytes)
    n, k = Z.shape
    assert k == F

    # standardize features on training set
    f_mean = Z.mean(axis=0)
    f_std = Z.std(axis=0)
    f_std[f_std == 0] = 1.0
    Z = (Z - f_mean) / f_std

    rng = np.random.default_rng(SEED)
    # Xavier init
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # forward
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            g = softmax_grad(logits, yy)
            # backward
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(0)
            gh = (g @ W2.T) * (a > 0)
            grad_W1 = z.T @ gh + L2 * W1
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

    # pack weights: magic, F, H, C, f_mean[F], f_std[F], W1[F*H], b1[H], W2[H*C], b2[C]
    magic = 0x414E4F4D  # 'ANOM'
    out = struct.pack("<4i", magic, F, H, C)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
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
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x414E4F4D) { fprintf(stderr, "bad magic\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (F != 10 || C != 2 || H != 24) { fprintf(stderr, "unexpected dims\n"); return 3; }

    // weights layout after header (4 int32 = 16 bytes):
    // f_mean[F], f_std[F], W1[F*H], b1[H], W2[H*C], b2[C]
    size_t expected = 16
        + F * 4 + F * 4
        + (size_t)F * H * 4 + H * 4
        + (size_t)H * C * 4 + C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(wb + 16);
    const float *f_mean = p; p += F;
    const float *f_std = p; p += F;
    const float *W1 = p; p += F * H;
    const float *b1 = p; p += H;
    const float *W2 = p; p += H * C;
    const float *b2 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // convert to centered float and compute features in one pass
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j] - 127.5f;

        // feature 0: mean
        float sum = 0.0f;
        for (int j = 0; j < 64; j++) sum += xf[j];
        float mean = sum / 64.0f;

        // feature 1: variance
        float var = 0.0f;
        for (int j = 0; j < 64; j++) { float d = xf[j] - mean; var += d * d; }
        var /= 64.0f;

        // first differences (63)
        float d1[63];
        float sum_abs_d1 = 0.0f, max_abs_d1 = 0.0f;
        for (int j = 0; j < 63; j++) {
            float d = xf[j+1] - xf[j];
            d1[j] = d;
            float ad = fabsf(d);
            sum_abs_d1 += ad;
            if (ad > max_abs_d1) max_abs_d1 = ad;
        }
        float mean_abs_d1 = sum_abs_d1 / 63.0f;

        // second differences (62)
        float sum_abs_d2 = 0.0f, max_abs_d2 = 0.0f;
        for (int j = 0; j < 62; j++) {
            float dd = d1[j+1] - d1[j];
            float add = fabsf(dd);
            sum_abs_d2 += add;
            if (add > max_abs_d2) max_abs_d2 = add;
        }
        float mean_abs_d2 = sum_abs_d2 / 62.0f;

        // zero crossings of d1 (62 pairs)
        int zc = 0;
        for (int j = 0; j < 62; j++) if (d1[j] * d1[j+1] < 0.0f) zc++;
        float zc_rate = (float)zc / 62.0f;

        // autocorrelations
        float sum_sq = 0.0f;
        for (int j = 0; j < 64; j++) sum_sq += xf[j] * xf[j];
        float inv_sum_sq = (sum_sq > 1e-6f) ? 1.0f / sum_sq : 0.0f;

        float ac1 = 0.0f, ac2 = 0.0f, ac3 = 0.0f;
        for (int j = 1; j < 64; j++) ac1 += xf[j] * xf[j-1];
        for (int j = 2; j < 64; j++) ac2 += xf[j] * xf[j-2];
        for (int j = 3; j < 64; j++) ac3 += xf[j] * xf[j-3];
        ac1 *= inv_sum_sq; ac2 *= inv_sum_sq; ac3 *= inv_sum_sq;

        // assemble features
        float feats[10] = {mean, var, mean_abs_d1, max_abs_d1, mean_abs_d2, max_abs_d2, zc_rate, ac1, ac2, ac3};

        // standardize
        for (int j = 0; j < 10; j++) feats[j] = (feats[j] - f_mean[j]) / f_std[j];

        // layer 1: 10 -> H
        for (int u = 0; u < H; u++) {
            float acc = b1[u];
            for (int j = 0; j < 10; j++) acc += feats[j] * W1[j * H + u];
            h[u] = acc > 0.0f ? acc : 0.0f;  // ReLU
        }

        // layer 2: H -> C
        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            for (int u = 0; u < H; u++) acc += h[u] * W2[u * C + c];
            logits[c] = acc;
        }

        // argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```