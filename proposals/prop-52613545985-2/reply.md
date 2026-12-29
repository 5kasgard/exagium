```hypothesis
Family: statfeat (statistical feature extractor + small MLP). The 64-sample windows are quantized noisy sinusoids; anomalies are spikes, level shifts, and frequency changes. Handcrafted time-domain features (moments, differences, autocorrelations, half-window contrasts) capture these distortions far better than per-byte linear models, while a 16-unit ReLU MLP on 16 features stays extremely fast. If dev accuracy ≤ 0.975 or instructions/item > 10k, the approach fails.
```

```python
"""statfeat: statistical feature extractor + 1-hidden-layer MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Features (16): mean, std, min, max, kurtosis, skew, half-mean-diff, half-std-ratio,
mean|Δ1|, max|Δ1|, mean|Δ2|, zero-cross-rate, acf1, acf2, acf3, mean|dev|.
Exported: magic STF1, n_feat, H, C, feat_mean[n], feat_std[n], W1[n][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x31465453  # 'STF1' little-endian
N_FEAT = 16


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dequantize(bytes_arr):
    """bytes 0..255 -> float approx (x+4)/8*255 rounded"""
    return (bytes_arr.astype(np.float32) / 255.0) * 8.0 - 4.0


def extract_features(X_bytes):
    """X_bytes: (n, 64) uint8 -> (n, 16) float32 features"""
    n = X_bytes.shape[0]
    feats = np.zeros((n, N_FEAT), dtype=np.float32)
    for i in range(n):
        x = dequantize(X_bytes[i])
        mu = x.mean()
        xc = x - mu
        var = (xc * xc).mean()
        std = math.sqrt(var + 1e-8)
        # 0: mean
        feats[i, 0] = mu
        # 1: std
        feats[i, 1] = std
        # 2: min
        feats[i, 2] = x.min()
        # 3: max
        feats[i, 3] = x.max()
        # 4: kurtosis (excess)
        m4 = (xc ** 4).mean()
        feats[i, 4] = m4 / (var * var + 1e-8) - 3.0
        # 5: skew
        m3 = (xc ** 3).mean()
        feats[i, 5] = m3 / (std * var + 1e-8)
        # 6: half-mean-diff (first 32 - last 32)
        feats[i, 6] = x[:32].mean() - x[32:].mean()
        # 7: half-std-ratio
        std1 = x[:32].std()
        std2 = x[32:].std()
        feats[i, 7] = std1 / (std2 + 1e-8)
        # 8: mean |Δ1|
        d1 = np.abs(x[1:] - x[:-1])
        feats[i, 8] = d1.mean()
        # 9: max |Δ1|
        feats[i, 9] = d1.max()
        # 10: mean |Δ2|
        d2 = np.abs(x[2:] - 2 * x[1:-1] + x[:-2])
        feats[i, 10] = d2.mean()
        # 11: zero-crossing rate of xc
        zc = ((xc[1:] * xc[:-1]) < 0).sum()
        feats[i, 11] = zc / 63.0
        # 12,13,14: autocorr lag 1,2,3
        denom = (xc * xc).sum() + 1e-8
        feats[i, 12] = (xc[1:] * xc[:-1]).sum() / denom
        feats[i, 13] = (xc[2:] * xc[:-2]).sum() / denom
        feats[i, 14] = (xc[3:] * xc[:-3]).sum() / denom
        # 15: mean absolute deviation
        feats[i, 15] = np.abs(xc).mean()
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2 and X_bytes.shape[1] == 64

    Z = extract_features(X_bytes)  # (n, 16)
    # normalize features
    feat_mu = Z.mean(axis=0)
    feat_sd = Z.std(axis=0)
    feat_sd[feat_sd == 0] = 1.0
    Z = (Z - feat_mu) / feat_sd
    Z = Z.astype(np.float32)

    n, k = Z.shape
    assert k == N_FEAT

    rng = np.random.default_rng(SEED)
    # init
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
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
            gh = g @ W2.T
            gh[a <= 0] = 0.0  # ReLU mask
            grads = [
                z.T @ gh + L2 * W1,
                gh.sum(0),
                h.T @ g + L2 * W2,
                g.sum(0)
            ]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    out = struct.pack("<4i", MAGIC, N_FEAT, H, C)
    out += feat_mu.astype("<f4").tobytes()
    out += feat_sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* statfeat inference: ./infer weights.bin in.rec N
 * 16 statistical features + 1-hidden-layer ReLU MLP (H=16, C=2).
 * Weights format: magic STF1, n_feat, H, C, mean[n], std[n], W1[n][H], b1[H], W2[H][C], b2[C]. */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x31465453) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_feat = hd[1], H = hd[2], C = hd[3];
    if (n_feat != 16 || H != 16 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *feat_mean = p; p += n_feat;
    const float *feat_std  = p; p += n_feat;
    const float *W1 = p; p += (long)n_feat * H;
    const float *b1 = p; p += H;
    const float *W2 = p; p += (long)H * C;
    const float *b2 = p;

    long expected = 16 + 4L * (n_feat * 2 + (long)n_feat * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16], hidden[16], scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        /* dequantize to local float array */
        float s[64];
        for (int j = 0; j < 64; j++) s[j] = dequant(xi[j]);

        /* mean */
        float mu = 0.0f;
        for (int j = 0; j < 64; j++) mu += s[j];
        mu /= 64.0f;

        /* centered, variance, std */
        float xc[64], var = 0.0f;
        for (int j = 0; j < 64; j++) { xc[j] = s[j] - mu; var += xc[j] * xc[j]; }
        var /= 64.0f;
        float std = sqrtf(var + 1e-8f);

        /* min, max */
        float mn = s[0], mx = s[0];
        for (int j = 1; j < 64; j++) { if (s[j] < mn) mn = s[j]; if (s[j] > mx) mx = s[j]; }

        /* kurtosis, skew */
        float m4 = 0.0f, m3 = 0.0f;
        for (int j = 0; j < 64; j++) {
            float v = xc[j];
            float v2 = v * v;
            m3 += v * v2;
            m4 += v2 * v2;
        }
        m3 /= 64.0f; m4 /= 64.0f;
        float kurt = (var > 1e-8f) ? (m4 / (var * var) - 3.0f) : 0.0f;
        float skew = (std > 1e-8f) ? (m3 / (std * var)) : 0.0f;

        /* half-window stats */
        float mu1 = 0.0f, mu2 = 0.0f, var1 = 0.0f, var2 = 0.0f;
        for (int j = 0; j < 32; j++) mu1 += s[j];
        for (int j = 32; j < 64; j++) mu2 += s[j];
        mu1 /= 32.0f; mu2 /= 32.0f;
        for (int j = 0; j < 32; j++) { float d = s[j] - mu1; var1 += d * d; }
        for (int j = 32; j < 64; j++) { float d = s[j] - mu2; var2 += d * d; }
        float std1 = sqrtf(var1 / 32.0f + 1e-8f);
        float std2 = sqrtf(var2 / 32.0f + 1e-8f);
        float half_mean_diff = mu1 - mu2;
        float half_std_ratio = std1 / (std2 + 1e-8f);

        /* differences */
        float sum_abs_d1 = 0.0f, max_abs_d1 = 0.0f, sum_abs_d2 = 0.0f;
        for (int j = 1; j < 64; j++) {
            float d = fabsf(s[j] - s[j-1]);
            sum_abs_d1 += d;
            if (d > max_abs_d1) max_abs_d1 = d;
        }
        float mean_abs_d1 = sum_abs_d1 / 63.0f;
        for (int j = 2; j < 64; j++) {
            float d = fabsf(s[j] - 2.0f * s[j-1] + s[j-2]);
            sum_abs_d2 += d;
        }
        float mean_abs_d2 = sum_abs_d2 / 62.0f;

        /* zero-crossing rate of centered signal */
        int zc = 0;
        for (int j = 1; j < 64; j++) if (xc[j] * xc[j-1] < 0.0f) zc++;
        float zcr = zc / 63.0f;

        /* autocorrelations */
        float acf1 = 0.0f, acf2 = 0.0f, acf3 = 0.0f, denom = 0.0f;
        for (int j = 0; j < 64; j++) denom += xc[j] * xc[j];
        denom += 1e-8f;
        for (int j = 1; j < 64; j++) acf1 += xc[j] * xc[j-1];
        for (int j = 2; j < 64; j++) acf2 += xc[j] * xc[j-2];
        for (int j = 3; j < 64; j++) acf3 += xc[j] * xc[j-3];
        acf1 /= denom; acf2 /= denom; acf3 /= denom;

        /* mean absolute deviation */
        float mad = 0.0f;
        for (int j = 0; j < 64; j++) mad += fabsf(xc[j]);
        mad /= 64.0f;

        /* pack features */
        feat[0] = mu; feat[1] = std; feat[2] = mn; feat[3] = mx;
        feat[4] = kurt; feat[5] = skew; feat[6] = half_mean_diff; feat[7] = half_std_ratio;
        feat[8] = mean_abs_d1; feat[9] = max_abs_d1; feat[10] = mean_abs_d2; feat[11] = zcr;
        feat[12] = acf1; feat[13] = acf2; feat[14] = acf3; feat[15] = mad;

        /* normalize */
        for (int f = 0; f < 16; f++) feat[f] = (feat[f] - feat_mean[f]) / feat_std[f];

        /* hidden layer: ReLU(W1^T feat + b1) */
        for (int h = 0; h < H; h++) {
            float acc = b1[h];
            for (int f = 0; f < 16; f++) acc += feat[f] * W1[(long)f * H + h];
            hidden[h] = acc > 0.0f ? acc : 0.0f;
        }

        /* output layer */
        scores[0] = b2[0]; scores[1] = b2[1];
        for (int h = 0; h < H; h++) {
            scores[0] += hidden[h] * W2[(long)h * C + 0];
            scores[1] += hidden[h] * W2[(long)h * C + 1];
        }

        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```