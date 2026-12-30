```hypothesis
Family: featmlp (feature MLP). Compute 16 time-domain features per 64-sample window targeting the three anomaly types (spike, level shift, frequency change): mean, std, max|dev|, max 1st/2nd diff, zero-crossing rate, autocorr at lags 1,2,4,8,16, half-window mean/std diff, peak-to-peak, mean abs dev, max-diff/std. Train a 16→16 ReLU→2 MLP with Adam. Features capture temporal structure linear models miss; MLP adds nonlinearity. Expect >0.98 dev accuracy at ~5k instructions. Fails if features are insufficiently discriminative or MLP overfits the 10% anomaly rate.
```
```python
"""featmlp: 16 handcrafted time-domain features + 1-hidden-layer MLP (16 ReLU) for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
N_FEAT, N_HIDDEN = 16, 16
MAGIC = 0x4D4C5046  # 'FMLP' little-endian


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, N_FEAT), dtype=np.float32)
    xf = X.astype(np.float32)
    for i in range(n):
        x = xf[i]
        mean = x.mean()
        diff = x - mean
        var = (diff * diff).mean()
        std = math.sqrt(var + 1e-8)

        # 0: mean, 1: std
        f[i, 0] = mean
        f[i, 1] = std

        # 2: max |x - mean|
        f[i, 2] = np.abs(diff).max()

        # 3: max first diff
        d1 = x[1:] - x[:-1]
        f[i, 3] = np.abs(d1).max()

        # 4: max second diff
        d2 = x[2:] - 2 * x[1:-1] + x[:-2]
        f[i, 4] = np.abs(d2).max()

        # 5: zero crossing rate (on diff from mean)
        zc = ((diff[:-1] * diff[1:]) < 0).sum()
        f[i, 5] = zc / 63.0

        # 6-10: autocorr at lags 1,2,4,8,16
        for idx, lag in enumerate([1, 2, 4, 8, 16]):
            if lag < 64:
                num = (diff[:-lag] * diff[lag:]).sum()
                den = var * (64 - lag)
                f[i, 6 + idx] = num / den if den > 0 else 0.0
            else:
                f[i, 6 + idx] = 0.0

        # 11: mean diff halves
        f[i, 11] = x[32:].mean() - x[:32].mean()

        # 12: std diff halves
        f[i, 12] = x[32:].std() - x[:32].std()

        # 13: peak to peak
        f[i, 13] = x.max() - x.min()

        # 14: mean absolute deviation
        f[i, 14] = np.abs(diff).mean()

        # 15: max first diff / std
        f[i, 15] = f[i, 3] / (std + 1e-6)
    return f


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert X.shape[1] == 64

    # Features
    F = extract_features(X)
    # Normalize features (train statistics)
    feat_mean = F.mean(axis=0).astype(np.float32)
    feat_std = F.std(axis=0).astype(np.float32)
    feat_std[feat_std == 0] = 1.0
    Z = ((F - feat_mean) / feat_std).astype(np.float32)

    n, d = Z.shape
    assert d == N_FEAT

    rng = np.random.default_rng(SEED)
    # MLP: d -> H (ReLU) -> C
    W1 = (rng.uniform(-1, 1, (d, N_HIDDEN)) * math.sqrt(6.0 / d)).astype(np.float32)
    b1 = np.zeros(N_HIDDEN, np.float32)
    W2 = (rng.uniform(-1, 1, (N_HIDDEN, C)) * math.sqrt(6.0 / N_HIDDEN)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # forward
            h = z @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2
            g = softmax_grad(logits, yy)
            # backward
            grad_W2 = h_relu.T @ g + L2 * W2
            grad_b2 = g.sum(0)
            gh = g @ W2.T
            gh[h <= 0] = 0.0  # ReLU mask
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

    # Pack weights: magic, n_feat, n_hidden, n_classes, feat_mean, feat_std, W1, b1, W2, b2
    out = struct.pack("<4I", MAGIC, N_FEAT, N_HIDDEN, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* featmlp infer: ./infer weights.bin in.rec N
 * 16 features -> 16 ReLU -> 2 logits -> argmax. C11, libc+libm only. */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x4D4C5046) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_feat = hd[1], n_hidden = hd[2], n_class = hd[3];
    if (n_feat != 16 || n_hidden != 16 || n_class != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    /* expected bytes: 16 (header) + 16*4*2 (mean,std) + 16*16*4 (W1) + 16*4 (b1) + 16*2*4 (W2) + 2*4 (b2) */
    size_t expected = 16 + 16*4*2 + 16*16*4 + 16*4 + 16*2*4 + 2*4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *feat_mean = p; p += 16;
    const float *feat_std  = p; p += 16;
    const float *W1 = p; p += 16 * 16;
    const float *b1 = p; p += 16;
    const float *W2 = p; p += 16 * 2;
    const float *b2 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16], hidden[16], logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        /* convert to float */
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];

        /* 0: mean */
        float mean = 0.0f;
        for (int j = 0; j < 64; j++) mean += xf[j];
        mean /= 64.0f;

        /* 1: std, 2: max|dev|, 14: mean|dev|, 13: peak-to-peak */
        float var = 0.0f, max_abs_dev = 0.0f, mean_abs_dev = 0.0f, minv = xf[0], maxv = xf[0];
        for (int j = 0; j < 64; j++) {
            float d = xf[j] - mean;
            var += d * d;
            float ad = fabsf(d);
            if (ad > max_abs_dev) max_abs_dev = ad;
            mean_abs_dev += ad;
            if (xf[j] < minv) minv = xf[j];
            if (xf[j] > maxv) maxv = xf[j];
        }
        var /= 64.0f;
        float std = sqrtf(var + 1e-8f);
        mean_abs_dev /= 64.0f;
        feat[0] = mean;
        feat[1] = std;
        feat[2] = max_abs_dev;
        feat[13] = maxv - minv;
        feat[14] = mean_abs_dev;

        /* 3: max first diff, 4: max second diff, 5: zero crossings, 15: max_diff/std */
        float max_d1 = 0.0f, max_d2 = 0.0f;
        int zc = 0;
        float prev_diff = xf[1] - xf[0] - mean + mean; /* xf[1]-xf[0] */
        if (fabsf(prev_diff) > max_d1) max_d1 = fabsf(prev_diff);
        for (int j = 1; j < 63; j++) {
            float d1 = xf[j+1] - xf[j];
            float ad1 = fabsf(d1);
            if (ad1 > max_d1) max_d1 = ad1;
            if (j < 62) {
                float d2 = xf[j+2] - 2.0f*xf[j+1] + xf[j];
                float ad2 = fabsf(d2);
                if (ad2 > max_d2) max_d2 = ad2;
            }
            /* zero crossing on (x - mean) */
            float diff_curr = xf[j] - mean;
            float diff_prev = xf[j-1] - mean;
            if (diff_prev * diff_curr < 0.0f) zc++;
        }
        feat[3] = max_d1;
        feat[4] = max_d2;
        feat[5] = (float)zc / 63.0f;
        feat[15] = max_d1 / (std + 1e-6f);

        /* 6-10: autocorr at lags 1,2,4,8,16 */
        int lags[5] = {1, 2, 4, 8, 16};
        for (int li = 0; li < 5; li++) {
            int lag = lags[li];
            float num = 0.0f;
            for (int j = 0; j < 64 - lag; j++) {
                num += (xf[j] - mean) * (xf[j+lag] - mean);
            }
            float den = var * (64 - lag);
            feat[6 + li] = (den > 0.0f) ? num / den : 0.0f;
        }

        /* 11: mean diff halves, 12: std diff halves */
        float mean1 = 0.0f, mean2 = 0.0f, var1 = 0.0f, var2 = 0.0f;
        for (int j = 0; j < 32; j++) {
            mean1 += xf[j];
            mean2 += xf[j+32];
        }
        mean1 /= 32.0f; mean2 /= 32.0f;
        for (int j = 0; j < 32; j++) {
            float d1 = xf[j] - mean1;
            float d2 = xf[j+32] - mean2;
            var1 += d1 * d1;
            var2 += d2 * d2;
        }
        var1 /= 32.0f; var2 /= 32.0f;
        feat[11] = mean2 - mean1;
        feat[12] = sqrtf(var2 + 1e-8f) - sqrtf(var1 + 1e-8f);

        /* normalize */
        for (int j = 0; j < 16; j++) {
            feat[j] = (feat[j] - feat_mean[j]) / feat_std[j];
        }

        /* hidden = ReLU(feat @ W1 + b1) */
        for (int h = 0; h < 16; h++) {
            float sum = b1[h];
            for (int j = 0; j < 16; j++) sum += feat[j] * W1[j * 16 + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        /* logits = hidden @ W2 + b2 */
        for (int c = 0; c < 2; c++) {
            float sum = b2[c];
            for (int h = 0; h < 16; h++) sum += hidden[h] * W2[h * 2 + c];
            logits[c] = sum;
        }

        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```