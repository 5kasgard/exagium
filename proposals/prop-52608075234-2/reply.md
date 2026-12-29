```hypothesis
Family label-anomfeat: 16 hand-crafted temporal features (moments, differences, autocorr, outliers, skew/kurt) + 2-layer MLP (16→32→2). Captures spike, level-shift, freq-change anomalies better than raw-byte linear model. Fails if dev accuracy < 0.98.
```
```python
import json, math, struct, sys
import numpy as np

H = 32
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(X_bytes):
    n = X_bytes.shape[0]
    feats = np.zeros((n, 16), dtype=np.float32)
    scale = np.float32(8.0 / 255.0)
    offset = np.float32(-4.0)
    X = X_bytes.astype(np.float32) * scale + offset
    for i in range(n):
        x = X[i]
        mu = x.mean()
        sd = x.std()
        if sd == 0:
            sd = np.float32(1.0)
        diff = x[1:] - x[:-1]
        diff2 = diff[1:] - diff[:-1]
        feats[i, 0] = mu
        feats[i, 1] = sd
        feats[i, 2] = x.max() - x.min()
        feats[i, 3] = diff.max()
        feats[i, 4] = diff.min()
        feats[i, 5] = diff.std()
        feats[i, 6] = np.abs(diff).mean()
        feats[i, 7] = diff2.max()
        feats[i, 8] = diff2.std()
        x_sq_sum = np.sum(x * x)
        if x_sq_sum > 0:
            feats[i, 9] = np.sum(x[:-1] * x[1:]) / x_sq_sum
            feats[i, 10] = np.sum(x[:-2] * x[2:]) / x_sq_sum
        else:
            feats[i, 9] = 0.0
            feats[i, 10] = 0.0
        feats[i, 11] = np.sum(x[:-1] * x[1:] < 0)
        feats[i, 12] = np.sum(x > mu + 3 * sd)
        feats[i, 13] = np.sum(x < mu - 3 * sd)
        z = (x - mu) / sd
        feats[i, 14] = np.mean(z ** 3)
        feats[i, 15] = np.mean(z ** 4) - 3.0
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2
    d = card["input"]["bytes"]
    assert d == 64

    rng = np.random.default_rng(SEED)

    Z = compute_features(X_bytes)
    n, k = Z.shape
    assert k == 16

    feat_mean = Z.mean(axis=0)
    feat_std = Z.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    Z = (Z - feat_mean) / feat_std
    Z = Z.astype(np.float32)

    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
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

            a = z @ W1 + b1
            h = np.maximum(a, 0)
            g = sg(h @ W2 + b2)
            gh = (g @ W2.T) * (a > 0)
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
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    out = struct.pack("<4i", 0x414E4F46, 16, H, C)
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
    if (nw < 16 || hd[0] != 0x414E4F46) { fprintf(stderr, "bad weights\n"); return 3; }
    int n_features = hd[1], H = hd[2], C = hd[3];
    if (n_features != 16 || C != 2 || H != 32) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + (long)n_features * 4 * 2 + (long)n_features * H * 4 + H * 4 + (long)H * C * 4 + C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *feat_mean = (const float *)(hd + 4);
    const float *feat_std = feat_mean + n_features;
    const float *W1 = feat_std + n_features;
    const float *b1 = W1 + (long)n_features * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *features = malloc(sizeof(float) * n_features);
    float *hidden = malloc(sizeof(float) * H);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        float sig[64];
        for (int j = 0; j < 64; j++) {
            sig[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;
        }

        float mu = 0.0f;
        for (int j = 0; j < 64; j++) mu += sig[j];
        mu /= 64.0f;

        float var = 0.0f;
        float xmin = sig[0], xmax = sig[0];
        for (int j = 0; j < 64; j++) {
            float d = sig[j] - mu;
            var += d * d;
            if (sig[j] < xmin) xmin = sig[j];
            if (sig[j] > xmax) xmax = sig[j];
        }
        float sd = sqrtf(var / 64.0f);
        if (sd == 0.0f) sd = 1.0f;

        float diff[63];
        for (int j = 0; j < 63; j++) diff[j] = sig[j+1] - sig[j];
        float diff2[62];
        for (int j = 0; j < 62; j++) diff2[j] = diff[j+1] - diff[j];

        float max_diff = diff[0], min_diff = diff[0], sum_abs_diff = 0.0f;
        float mean_diff = 0.0f;
        for (int j = 0; j < 63; j++) {
            if (diff[j] > max_diff) max_diff = diff[j];
            if (diff[j] < min_diff) min_diff = diff[j];
            sum_abs_diff += fabsf(diff[j]);
            mean_diff += diff[j];
        }
        mean_diff /= 63.0f;
        float var_diff = 0.0f;
        for (int j = 0; j < 63; j++) {
            float d = diff[j] - mean_diff;
            var_diff += d * d;
        }
        float sd_diff = sqrtf(var_diff / 63.0f);

        float max_diff2 = diff2[0], mean_diff2 = 0.0f;
        for (int j = 0; j < 62; j++) {
            if (diff2[j] > max_diff2) max_diff2 = diff2[j];
            mean_diff2 += diff2[j];
        }
        mean_diff2 /= 62.0f;
        float var_diff2 = 0.0f;
        for (int j = 0; j < 62; j++) {
            float d = diff2[j] - mean_diff2;
            var_diff2 += d * d;
        }
        float sd_diff2 = sqrtf(var_diff2 / 62.0f);

        float ac1_num = 0.0f, ac2_num = 0.0f, ac_den = 0.0f;
        for (int j = 0; j < 63; j++) ac1_num += sig[j] * sig[j+1];
        for (int j = 0; j < 62; j++) ac2_num += sig[j] * sig[j+2];
        for (int j = 0; j < 64; j++) ac_den += sig[j] * sig[j];
        float ac1 = (ac_den > 0) ? ac1_num / ac_den : 0.0f;
        float ac2 = (ac_den > 0) ? ac2_num / ac_den : 0.0f;

        int zc = 0;
        for (int j = 0; j < 63; j++) if (sig[j] * sig[j+1] < 0) zc++;

        int out_high = 0, out_low = 0;
        float thr_high = mu + 3.0f * sd;
        float thr_low = mu - 3.0f * sd;
        for (int j = 0; j < 64; j++) {
            if (sig[j] > thr_high) out_high++;
            if (sig[j] < thr_low) out_low++;
        }

        float skew = 0.0f, kurt = 0.0f;
        for (int j = 0; j < 64; j++) {
            float z = (sig[j] - mu) / sd;
            float z2 = z * z;
            skew += z2 * z;
            kurt += z2 * z2;
        }
        skew /= 64.0f;
        kurt = kurt / 64.0f - 3.0f;

        features[0] = mu;
        features[1] = sd;
        features[2] = xmax - xmin;
        features[3] = max_diff;
        features[4] = min_diff;
        features[5] = sd_diff;
        features[6] = sum_abs_diff / 63.0f;
        features[7] = max_diff2;
        features[8] = sd_diff2;
        features[9] = ac1;
        features[10] = ac2;
        features[11] = (float)zc;
        features[12] = (float)out_high;
        features[13] = (float)out_low;
        features[14] = skew;
        features[15] = kurt;

        for (int f = 0; f < n_features; f++) {
            features[f] = (features[f] - feat_mean[f]) / feat_std[f];
        }

        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int f = 0; f < n_features; f++) {
                sum += features[f] * W1[(long)f * H + h];
            }
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) {
                sum += hidden[h] * W2[(long)h * C + c];
            }
            scores[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```