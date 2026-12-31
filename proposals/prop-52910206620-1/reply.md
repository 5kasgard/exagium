```hypothesis
Family: label-anomfeat (feature-based MLP for anomaly detection).
Why: The anomaly task has structured temporal patterns (spikes, level shifts, frequency changes) that are poorly captured by per-byte linear models. Handcrafted features (statistics, differences, autocorrelations) summarize the 64-byte window into 15 informative numbers, allowing a tiny MLP (15→16→2) to separate classes with far fewer parameters and lower inference cost than label-linear's 64×256 lookup tables.
Failure signal: If dev accuracy does not exceed label-linear (≈0.95) or if inference cost (instructions/item) is higher.
```

```python
import json, math, struct, sys

import numpy as np

# Architecture
H = 16            # hidden units (0 = linear)
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, 15), dtype=np.float32)
    x = X.astype(np.float32)
    # 0: mean, 1: std, 2: min, 3: max
    f[:, 0] = x.mean(axis=1)
    f[:, 1] = x.std(axis=1)
    f[:, 2] = x.min(axis=1)
    f[:, 3] = x.max(axis=1)
    # first differences (63)
    d1 = x[:, 1:] - x[:, :-1]
    f[:, 4] = d1.mean(axis=1)
    f[:, 5] = d1.std(axis=1)
    f[:, 6] = np.abs(d1).max(axis=1)
    # second differences (62)
    d2 = d1[:, 1:] - d1[:, :-1]
    f[:, 7] = d2.mean(axis=1)
    f[:, 8] = d2.std(axis=1)
    # 9: zero crossings in d1
    f[:, 9] = ((d1[:, :-1] * d1[:, 1:]) < 0).sum(axis=1)
    # autocorrelations lag 1..5
    for lag in range(1, 6):
        x1 = x[:, :-lag]
        x2 = x[:, lag:]
        mx1 = x1.mean(axis=1, keepdims=True)
        mx2 = x2.mean(axis=1, keepdims=True)
        v1 = ((x1 - mx1) ** 2).sum(axis=1)
        v2 = ((x2 - mx2) ** 2).sum(axis=1)
        cov = ((x1 - mx1) * (x2 - mx2)).sum(axis=1)
        f[:, 9 + lag] = cov / (np.sqrt(v1 * v2) + 1e-8)
    return f

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    # Feature extraction
    F = compute_features(X)          # (n, 15)
    n, d = F.shape
    rng = np.random.default_rng(SEED)

    # Normalize features on training set
    fmean = F.mean(axis=0).astype(np.float32)
    fstd  = F.std(axis=0).astype(np.float32)
    fstd[fstd == 0] = 1.0
    Z = ((F - fmean) / fstd).astype(np.float32)

    # Model parameters
    if H:
        W1 = (rng.uniform(-1, 1, (d, H)) * math.sqrt(6.0 / d)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [W1, b1, W2, b2]
    else:
        W1 = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
        b1 = np.zeros(C, np.float32)
        params = [W1, b1]

    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            if H:
                a = z @ W1 + b1
                h = np.maximum(a, 0)
                g = softmax_grad(h @ W2 + b2, yy)
                gh = (g @ W2.T) * (a > 0)
                grads = [z.T @ gh + L2 * W1, gh.sum(0),
                         h.T @ g + L2 * W2, g.sum(0)]
            else:
                g = softmax_grad(z @ W1 + b1, yy)
                grads = [z.T @ g + L2 * W1, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights: magic, d, H, C, fmean[d], fstd[d], then model params
    magic = 0x414E4F4D  # 'MONA'
    out = struct.pack("<4i", magic, d, H, C)
    out += fmean.astype("<f4").tobytes()
    out += fstd.astype("<f4").tobytes()
    if H:
        out += params[0].astype("<f4").tobytes()  # W1
        out += params[1].astype("<f4").tobytes()  # b1
        out += params[2].astype("<f4").tobytes()  # W2
        out += params[3].astype("<f4").tobytes()  # b2
    else:
        out += params[0].astype("<f4").tobytes()  # W1
        out += params[1].astype("<f4").tobytes()  # b1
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
    if (nw < 16 || hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 15 || C != 2 || H < 0 || H > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }

    size_t expected = 16 + 4L * (2L * d + (H ? (long)d * H + H + (long)H * C + C : (long)d * C + C));
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *fmean = (const float *)(hd + 4);
    const float *fstd  = fmean + d;
    const float *W1 = fstd + d, *b1, *W2, *b2;
    if (H) {
        b1 = W1 + (long)d * H;
        W2 = b1 + H;
        b2 = W2 + (long)H * C;
    } else {
        b1 = W1 + (long)d * C;
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * d);
    float *hidden = H ? malloc(sizeof(float) * H) : NULL;
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        /* Compute 15 features from 64 bytes */
        float sum = 0, sum2 = 0, minv = 255, maxv = 0;
        for (int j = 0; j < 64; j++) {
            float v = xi[j];
            sum += v; sum2 += v * v;
            if (v < minv) minv = v;
            if (v > maxv) maxv = v;
        }
        float mean = sum / 64.0f;
        float std = sqrtf(fmaxf(0.0f, sum2 / 64.0f - mean * mean));

        /* first differences */
        float d1[63];
        float d1_sum = 0, d1_sum2 = 0, d1_maxabs = 0;
        for (int j = 0; j < 63; j++) {
            float v = xi[j + 1] - xi[j];
            d1[j] = v;
            d1_sum += v; d1_sum2 += v * v;
            float av = fabsf(v);
            if (av > d1_maxabs) d1_maxabs = av;
        }
        float d1_mean = d1_sum / 63.0f;
        float d1_std = sqrtf(fmaxf(0.0f, d1_sum2 / 63.0f - d1_mean * d1_mean));

        /* second differences */
        float d2[62];
        float d2_sum = 0, d2_sum2 = 0;
        for (int j = 0; j < 62; j++) {
            float v = d1[j + 1] - d1[j];
            d2[j] = v;
            d2_sum += v; d2_sum2 += v * v;
        }
        float d2_mean = d2_sum / 62.0f;
        float d2_std = sqrtf(fmaxf(0.0f, d2_sum2 / 62.0f - d2_mean * d2_mean));

        /* zero crossings in d1 */
        int zc = 0;
        for (int j = 0; j < 62; j++)
            if (d1[j] * d1[j + 1] < 0) zc++;

        /* autocorrelations lag 1..5 */
        float ac[5];
        for (int lag = 1; lag <= 5; lag++) {
            float sum1 = 0, sum2 = 0, sum12 = 0, var1 = 0, var2 = 0;
            int m = 64 - lag;
            for (int j = 0; j < m; j++) {
                float a = xi[j], b = xi[j + lag];
                sum1 += a; sum2 += b;
            }
            float m1 = sum1 / m, m2 = sum2 / m;
            for (int j = 0; j < m; j++) {
                float a = xi[j] - m1, b = xi[j + lag] - m2;
                sum12 += a * b; var1 += a * a; var2 += b * b;
            }
            ac[lag - 1] = sum12 / (sqrtf(var1 * var2) + 1e-8f);
        }

        feat[0] = (mean - fmean[0]) / fstd[0];
        feat[1] = (std  - fmean[1]) / fstd[1];
        feat[2] = (minv - fmean[2]) / fstd[2];
        feat[3] = (maxv - fmean[3]) / fstd[3];
        feat[4] = (d1_mean - fmean[4]) / fstd[4];
        feat[5] = (d1_std  - fmean[5]) / fstd[5];
        feat[6] = (d1_maxabs - fmean[6]) / fstd[6];
        feat[7] = (d2_mean - fmean[7]) / fstd[7];
        feat[8] = (d2_std  - fmean[8]) / fstd[8];
        feat[9] = (zc - fmean[9]) / fstd[9];
        for (int lag = 1; lag <= 5; lag++)
            feat[9 + lag] = (ac[lag - 1] - fmean[9 + lag]) / fstd[9 + lag];

        /* Forward pass */
        if (H) {
            for (int u = 0; u < H; u++) {
                float acc = b1[u];
                for (int j = 0; j < d; j++) acc += feat[j] * W1[(long)j * H + u];
                hidden[u] = acc > 0 ? acc : 0;
            }
            for (int c = 0; c < C; c++) {
                float acc = b2[c];
                for (int u = 0; u < H; u++) acc += hidden[u] * W2[(long)u * C + c];
                scores[c] = acc;
            }
        } else {
            for (int c = 0; c < C; c++) {
                float acc = b1[c];
                for (int j = 0; j < d; j++) acc += feat[j] * W1[(long)j * C + c];
                scores[c] = acc;
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```