```hypothesis
Anomaly windows are generated from sinusoids with three anomaly types: spike, level shift, frequency change.
Handcrafted temporal features (differences, autocorrelation, segment statistics) capture these distortions better than per-byte embeddings.
A linear model on 20 such features should exceed label-linear's 0.9695 accuracy with far fewer instructions per item.
If dev accuracy stays below 0.97, the feature set is insufficient.
```
```python
import json, math, struct, sys
import numpy as np

H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x414E4F4D  # 'ANOM'
FEATURE_DIM = 20

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(x_bytes):
    """x_bytes: (N, 64) uint8 -> (N, 20) float32"""
    x = x_bytes.astype(np.float32) / 255.0 * 8.0 - 4.0  # (N,64)
    N = x.shape[0]
    feats = np.zeros((N, FEATURE_DIM), np.float32)

    mean = x.mean(axis=1)
    var = x.var(axis=1)
    std = np.sqrt(var + 1e-8)
    feats[:, 0] = mean
    feats[:, 1] = var

    # skewness, kurtosis
    xc = x - mean[:, None]
    m3 = (xc**3).mean(axis=1)
    m4 = (xc**4).mean(axis=1)
    feats[:, 2] = m3 / (std**3 + 1e-8)
    feats[:, 3] = m4 / (std**4 + 1e-8) - 3.0

    # first differences
    d1 = x[:, 1:] - x[:, :-1]          # (N,63)
    feats[:, 4] = d1.mean(axis=1)
    feats[:, 5] = d1.var(axis=1)
    feats[:, 6] = np.abs(d1).max(axis=1)

    # second differences
    d2 = d1[:, 1:] - d1[:, :-1]        # (N,62)
    feats[:, 7] = d2.mean(axis=1)
    feats[:, 8] = d2.var(axis=1)
    feats[:, 9] = np.abs(d2).max(axis=1)

    # autocorrelation at lag 1,2,4
    for idx, lag in enumerate([1, 2, 4]):
        num = (xc[:, :-lag] * xc[:, lag:]).sum(axis=1)
        den = (var * (64 - lag) + 1e-8)
        feats[:, 10 + idx] = num / den

    # zero-crossing rate of d1
    zc = ((d1[:, :-1] * d1[:, 1:]) < 0).sum(axis=1)
    feats[:, 13] = zc / 62.0

    # range
    feats[:, 14] = x.max(axis=1) - x.min(axis=1)

    # median (approximate via partition)
    med = np.partition(x, 32, axis=1)[:, 32]
    feats[:, 15] = med

    # max absolute deviation from mean
    feats[:, 16] = np.abs(xc).max(axis=1)

    # outlier count (>3 std)
    feats[:, 17] = (np.abs(xc) > 3.0 * std[:, None]).sum(axis=1)

    # half statistics
    half1, half2 = x[:, :32], x[:, 32:]
    feats[:, 18] = half1.mean(axis=1) - half2.mean(axis=1)
    feats[:, 19] = half1.var(axis=1) - half2.var(axis=1)

    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]

    Z = extract_features(X_bytes)          # (N, 20)
    n, k = Z.shape
    assert k == FEATURE_DIM

    rng = np.random.default_rng(SEED)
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
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # softmax gradient
            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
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

    # write weights
    out = struct.pack("<4i", MAGIC, FEATURE_DIM, H, C)
    out += params[0].astype("<f4").tobytes()
    out += params[1].astype("<f4").tobytes()
    if H:
        out += params[2].astype("<f4").tobytes()
        out += params[3].astype("<f4").tobytes()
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

static void extract_features(const unsigned char *x_bytes, float *feat) {
    float x[64];
    for (int i = 0; i < 64; i++) x[i] = (x_bytes[i] / 255.0f) * 8.0f - 4.0f;

    float mean = 0.0f;
    for (int i = 0; i < 64; i++) mean += x[i];
    mean /= 64.0f;

    float var = 0.0f, m3 = 0.0f, m4 = 0.0f;
    for (int i = 0; i < 64; i++) {
        float d = x[i] - mean;
        float d2 = d * d;
        var += d2;
        m3 += d2 * d;
        m4 += d2 * d2;
    }
    var /= 64.0f;
    float std = sqrtf(var + 1e-8f);
    feat[0] = mean;
    feat[1] = var;
    feat[2] = m3 / (64.0f * std * std * std + 1e-8f);
    feat[3] = m4 / (64.0f * var * var + 1e-8f) - 3.0f;

    float d1[63];
    for (int i = 0; i < 63; i++) d1[i] = x[i+1] - x[i];
    float mean_d1 = 0.0f, var_d1 = 0.0f, max_abs_d1 = 0.0f;
    for (int i = 0; i < 63; i++) {
        mean_d1 += d1[i];
        float ad = fabsf(d1[i]);
        if (ad > max_abs_d1) max_abs_d1 = ad;
    }
    mean_d1 /= 63.0f;
    for (int i = 0; i < 63; i++) {
        float d = d1[i] - mean_d1;
        var_d1 += d * d;
    }
    var_d1 /= 63.0f;
    feat[4] = mean_d1;
    feat[5] = var_d1;
    feat[6] = max_abs_d1;

    float d2[62];
    for (int i = 0; i < 62; i++) d2[i] = d1[i+1] - d1[i];
    float mean_d2 = 0.0f, var_d2 = 0.0f, max_abs_d2 = 0.0f;
    for (int i = 0; i < 62; i++) {
        mean_d2 += d2[i];
        float ad = fabsf(d2[i]);
        if (ad > max_abs_d2) max_abs_d2 = ad;
    }
    mean_d2 /= 62.0f;
    for (int i = 0; i < 62; i++) {
        float d = d2[i] - mean_d2;
        var_d2 += d * d;
    }
    var_d2 /= 62.0f;
    feat[7] = mean_d2;
    feat[8] = var_d2;
    feat[9] = max_abs_d2;

    // autocorrelation lag 1,2,4
    for (int idx = 0; idx < 3; idx++) {
        int lag = (idx == 0) ? 1 : (idx == 1 ? 2 : 4);
        float num = 0.0f;
        for (int i = 0; i < 64 - lag; i++) num += (x[i] - mean) * (x[i+lag] - mean);
        feat[10 + idx] = num / (var * (64 - lag) + 1e-8f);
    }

    // zero-crossing rate of d1
    int zc = 0;
    for (int i = 0; i < 62; i++) if (d1[i] * d1[i+1] < 0.0f) zc++;
    feat[13] = zc / 62.0f;

    // range
    float xmin = x[0], xmax = x[0];
    for (int i = 1; i < 64; i++) {
        if (x[i] < xmin) xmin = x[i];
        if (x[i] > xmax) xmax = x[i];
    }
    feat[14] = xmax - xmin;

    // median (quickselect for 32nd element)
    float xs[64];
    memcpy(xs, x, sizeof(xs));
    for (int i = 0; i < 32; i++) {
        int min_idx = i;
        for (int j = i+1; j < 64; j++) if (xs[j] < xs[min_idx]) min_idx = j;
        float tmp = xs[i]; xs[i] = xs[min_idx]; xs[min_idx] = tmp;
    }
    feat[15] = xs[32];

    // max abs deviation from mean
    float max_abs_dev = 0.0f;
    for (int i = 0; i < 64; i++) {
        float ad = fabsf(x[i] - mean);
        if (ad > max_abs_dev) max_abs_dev = ad;
    }
    feat[16] = max_abs_dev;

    // outlier count (>3 std)
    int outliers = 0;
    for (int i = 0; i < 64; i++) if (fabsf(x[i] - mean) > 3.0f * std) outliers++;
    feat[17] = (float)outliers;

    // half statistics
    float sum1 = 0.0f, sum2 = 0.0f;
    for (int i = 0; i < 32; i++) sum1 += x[i];
    for (int i = 32; i < 64; i++) sum2 += x[i];
    float mean1 = sum1 / 32.0f, mean2 = sum2 / 32.0f;
    feat[18] = mean1 - mean2;

    float var1 = 0.0f, var2 = 0.0f;
    for (int i = 0; i < 32; i++) { float d = x[i] - mean1; var1 += d*d; }
    for (int i = 32; i < 64; i++) { float d = x[i] - mean2; var2 += d*d; }
    var1 /= 32.0f; var2 /= 32.0f;
    feat[19] = var1 - var2;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 20 || C < 1 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * ((long)d * (H ? H : C) + (H ? H : C) + (H ? (long)H * C + C : 0));
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W1 = (const float *)(hd + 4);
    const float *b1 = W1 + (long)d * (H ? H : C);
    const float *W2 = b1 + (H ? H : C);
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * d);
    float *hidden = H ? malloc(sizeof(float) * H) : NULL;
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        extract_features(xi, feat);

        if (H) {
            for (int h = 0; h < H; h++) {
                float sum = b1[h];
                for (int j = 0; j < d; j++) sum += feat[j] * W1[(long)j * H + h];
                hidden[h] = sum > 0.0f ? sum : 0.0f;
            }
            for (int c = 0; c < C; c++) {
                float sum = b2[c];
                for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
                scores[c] = sum;
            }
        } else {
            for (int c = 0; c < C; c++) {
                float sum = b1[c];
                for (int j = 0; j < d; j++) sum += feat[j] * W1[(long)j * C + c];
                scores[c] = sum;
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```