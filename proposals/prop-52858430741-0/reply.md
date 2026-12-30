```hypothesis
Family: anomfeat-mlp. Hand-crafted time-series features (statistics, differences, autocorrelations) capture the three anomaly types (spike, level shift, frequency change) better than per-byte linear models. A tiny MLP on 16 features should exceed label-linear accuracy with far fewer parameters and lower inference cost. Failure: if feature set misses the discriminative signal or MLP overfits the small training set.
```
```python
import json, math, struct, sys
import numpy as np

# hyper-parameters to tune on the last 20% of train.in (rows 3200..3999)
H_CHOICES = [0, 8, 16]          # hidden size, 0 = linear
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):        # X: (n, 64) uint8 -> (n, 16) float32
    n = X.shape[0]
    x = X.astype(np.float32)
    feats = np.empty((n, 16), np.float32)
    for i in range(n):
        xi = x[i]
        mu = xi.mean()
        centered = xi - mu
        var = (centered * centered).mean()
        std = math.sqrt(var) if var > 0 else 1.0
        # 0 mean, 1 std, 2 min, 3 max, 4 median
        feats[i, 0] = mu
        feats[i, 1] = std
        feats[i, 2] = xi.min()
        feats[i, 3] = xi.max()
        feats[i, 4] = np.median(xi)
        # 5 skewness, 6 kurtosis
        m3 = (centered ** 3).mean()
        m4 = (centered ** 4).mean()
        feats[i, 5] = m3 / (std ** 3) if std > 0 else 0.0
        feats[i, 6] = m4 / (var * var) - 3.0 if var > 0 else 0.0
        # differences
        diff = xi[1:] - xi[:-1]
        adiff = np.abs(diff)
        feats[i, 7] = adiff.mean()                     # mean_abs_diff
        feats[i, 8] = adiff.max()                      # max_abs_diff
        feats[i, 9] = diff.std()                       # diff_std
        feats[i, 10] = (adiff > 3 * std).sum()         # count_large_diff
        # zero crossings of centered signal
        zc = ((centered[:-1] * centered[1:]) < 0).sum()
        feats[i, 11] = zc
        # autocorrelations lag 1,2,3
        denom = (centered * centered).sum()
        if denom > 0:
            feats[i, 12] = (centered[:-1] * centered[1:]).sum() / denom
            feats[i, 13] = (centered[:-2] * centered[2:]).sum() / denom
            feats[i, 14] = (centered[:-3] * centered[3:]).sum() / denom
        else:
            feats[i, 12] = feats[i, 13] = feats[i, 14] = 0.0
        # high-frequency energy (second difference)
        d2 = xi[2:] - 2 * xi[1:-1] + xi[:-2]
        feats[i, 15] = (d2 * d2).sum() / max(1, len(d2))
    return feats

def train_model(Z, y, H, rng):
    n, k = Z.shape
    C = 2
    if H:
        W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [W1, b1, W2, b2]
    else:
        W1 = np.zeros((k, C), np.float32)
        b1 = np.zeros(C, np.float32)
        params = [W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)
            if H:
                a = z @ W1 + b1
                h = np.maximum(a, 0)
                g = sg(h @ W2 + b2)
                gh = (g @ W2.T) * (a > 0)
                grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            else:
                g = sg(z @ W1 + b1)
                grads = [z.T @ g + L2 * W1, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return params

def evaluate(Z, y, params, H):
    if H:
        W1, b1, W2, b2 = params
        a = Z @ W1 + b1
        h = np.maximum(a, 0)
        logits = h @ W2 + b2
    else:
        W1, b1 = params
        logits = Z @ W1 + b1
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    tune_start = n * 4 // 5                     # last 20%
    X_train, y_train = X[:tune_start], y[:tune_start]
    X_tune, y_tune = X[tune_start:], y[tune_start:]

    # compute features on all data
    F_all = compute_features(X)
    F_train, F_tune = F_all[:tune_start], F_all[tune_start:]

    # standardize features using training statistics
    f_mean = F_train.mean(axis=0).astype(np.float32)
    f_std = F_train.std(axis=0).astype(np.float32)
    f_std[f_std == 0] = 1.0
    Z_train = ((F_train - f_mean) / f_std).astype(np.float32)
    Z_tune = ((F_tune - f_mean) / f_std).astype(np.float32)

    # hyper-parameter search
    best_acc, best_H, best_params = -1, 0, None
    rng = np.random.default_rng(SEED)
    for H in H_CHOICES:
        params = train_model(Z_train, y_train, H, rng)
        acc = evaluate(Z_tune, y_tune, params, H)
        if acc > best_acc:
            best_acc, best_H, best_params = acc, H, params

    # retrain on all data with best H
    Z_all = ((F_all - f_mean) / f_std).astype(np.float32)
    rng = np.random.default_rng(SEED)
    final_params = train_model(Z_all, y, best_H, rng)

    # write weights.bin
    # magic 0x414E4F4D ("ANOM"), F=16, H, C=2
    # float32: feature_mean[16], feature_std[16]
    # then model weights as in label-linear
    F = 16
    C = 2
    H = best_H
    W = H if H else C
    out = struct.pack("<4i", 0x414E4F4D, F, H, C)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
    if H:
        W1, b1, W2, b2 = final_params
        out += W1.astype("<f4").tobytes()
        out += b1.astype("<f4").tobytes()
        out += W2.astype("<f4").tobytes()
        out += b2.astype("<f4").tobytes()
    else:
        W1, b1 = final_params
        out += W1.astype("<f4").tobytes()
        out += b1.astype("<f4").tobytes()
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

/* compute the 16 features for one 64-byte window */
static void compute_features(const unsigned char *xi, float *feat) {
    float x[64];
    for (int i = 0; i < 64; i++) x[i] = (float)xi[i];

    float sum = 0.0f;
    for (int i = 0; i < 64; i++) sum += x[i];
    float mu = sum / 64.0f;

    float var = 0.0f;
    for (int i = 0; i < 64; i++) { float d = x[i] - mu; var += d * d; }
    var /= 64.0f;
    float std = var > 0.0f ? sqrtf(var) : 1.0f;

    feat[0] = mu;
    feat[1] = std;

    float mn = x[0], mx = x[0];
    for (int i = 1; i < 64; i++) { if (x[i] < mn) mn = x[i]; if (x[i] > mx) mx = x[i]; }
    feat[2] = mn;
    feat[3] = mx;

    /* median: sort a copy */
    float sorted[64];
    memcpy(sorted, x, 64 * sizeof(float));
    for (int i = 1; i < 64; i++) {
        float key = sorted[i]; int j = i - 1;
        while (j >= 0 && sorted[j] > key) { sorted[j + 1] = sorted[j]; j--; }
        sorted[j + 1] = key;
    }
    feat[4] = (sorted[31] + sorted[32]) * 0.5f;

    /* skewness, kurtosis */
    float m3 = 0.0f, m4 = 0.0f;
    for (int i = 0; i < 64; i++) {
        float d = x[i] - mu;
        float d2 = d * d;
        m3 += d2 * d;
        m4 += d2 * d2;
    }
    m3 /= 64.0f; m4 /= 64.0f;
    feat[5] = std > 0.0f ? m3 / (std * std * std) : 0.0f;
    feat[6] = var > 0.0f ? m4 / (var * var) - 3.0f : 0.0f;

    /* differences */
    float diff[63], adiff[63];
    for (int i = 0; i < 63; i++) { diff[i] = x[i + 1] - x[i]; adiff[i] = fabsf(diff[i]); }

    float sum_adiff = 0.0f, max_adiff = 0.0f;
    for (int i = 0; i < 63; i++) { sum_adiff += adiff[i]; if (adiff[i] > max_adiff) max_adiff = adiff[i]; }
    feat[7] = sum_adiff / 63.0f;
    feat[8] = max_adiff;

    float diff_mean = 0.0f;
    for (int i = 0; i < 63; i++) diff_mean += diff[i];
    diff_mean /= 63.0f;
    float diff_var = 0.0f;
    for (int i = 0; i < 63; i++) { float d = diff[i] - diff_mean; diff_var += d * d; }
    feat[9] = sqrtf(diff_var / 63.0f);

    int count_large = 0;
    for (int i = 0; i < 63; i++) if (adiff[i] > 3.0f * std) count_large++;
    feat[10] = (float)count_large;

    /* zero crossings of centered signal */
    int zc = 0;
    for (int i = 0; i < 63; i++) {
        float c1 = x[i] - mu, c2 = x[i + 1] - mu;
        if (c1 * c2 < 0.0f) zc++;
    }
    feat[11] = (float)zc;

    /* autocorrelations lag 1,2,3 */
    float denom = 0.0f;
    for (int i = 0; i < 64; i++) { float d = x[i] - mu; denom += d * d; }
    if (denom > 0.0f) {
        float num1 = 0.0f, num2 = 0.0f, num3 = 0.0f;
        for (int i = 0; i < 63; i++) num1 += (x[i] - mu) * (x[i + 1] - mu);
        for (int i = 0; i < 62; i++) num2 += (x[i] - mu) * (x[i + 2] - mu);
        for (int i = 0; i < 61; i++) num3 += (x[i] - mu) * (x[i + 3] - mu);
        feat[12] = num1 / denom;
        feat[13] = num2 / denom;
        feat[14] = num3 / denom;
    } else {
        feat[12] = feat[13] = feat[14] = 0.0f;
    }

    /* high-frequency energy: sum of squared second differences */
    float d2_sum = 0.0f;
    for (int i = 0; i < 62; i++) {
        float d2 = x[i + 2] - 2.0f * x[i + 1] + x[i];
        d2_sum += d2 * d2;
    }
    feat[15] = d2_sum / 62.0f;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (F != 16 || C != 2 || nw != 24 + 4L * (2 * F + (H ? F * H + H + H * C + C : F * C + C))) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *f_mean = (const float *)(hd + 6);
    const float *f_std = f_mean + F;
    const float *W1 = f_std + F;
    const float *b1 = W1 + (H ? F * H : F * C);
    const float *W2 = b1 + (H ? H : C);
    const float *b2 = W2 + (H ? H * C : 0);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16];
    float *hidden = H ? malloc(H * sizeof(float)) : NULL;
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        compute_features(xi, feat);
        for (int j = 0; j < F; j++) feat[j] = (feat[j] - f_mean[j]) / f_std[j];

        if (H) {
            for (int h = 0; h < H; h++) {
                float sum = b1[h];
                for (int j = 0; j < F; j++) sum += feat[j] * W1[j * H + h];
                hidden[h] = sum > 0.0f ? sum : 0.0f;
            }
            for (int c = 0; c < C; c++) {
                float sum = b2[c];
                for (int h = 0; h < H; h++) sum += hidden[h] * W2[h * C + c];
                scores[c] = sum;
            }
        } else {
            for (int c = 0; c < C; c++) {
                float sum = b1[c];
                for (int j = 0; j < F; j++) sum += feat[j] * W1[j * C + c];
                scores[c] = sum;
            }
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```