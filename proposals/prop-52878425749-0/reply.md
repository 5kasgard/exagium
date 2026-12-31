```hypothesis
Family: statlin (statistical linear). Compute 7 handcrafted time-series features per 64-sample window (mean, std, max, min, max diff, zero-crossings, lag-1 autocorrelation), z-score them using training statistics, and train a logistic regression with Adam. Anomalies (spike, level shift, frequency change) strongly affect these statistics, so a linear model on them should capture the signal efficiently. Inference is extremely cheap (≈500 ops/item). If dev accuracy does not exceed 0.975 at <2000 instructions, the feature set is insufficient.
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
    n = X.shape[0]
    f = np.zeros((n, 7), dtype=np.float32)
    Xf = X.astype(np.float32)
    f[:, 0] = Xf.mean(axis=1)                       # mean
    f[:, 1] = Xf.std(axis=1)                        # std
    f[:, 2] = Xf.max(axis=1)                        # max
    f[:, 3] = Xf.min(axis=1)                        # min
    diff = np.abs(Xf[:, 1:] - Xf[:, :-1])
    f[:, 4] = diff.max(axis=1)                      # max absolute diff
    # zero crossings after removing mean
    Xc = Xf - f[:, 0:1]
    signs = np.sign(Xc)
    zero_cross = ((signs[:, :-1] * signs[:, 1:]) < 0).sum(axis=1)
    f[:, 5] = zero_cross.astype(np.float32)         # zero-crossing count
    # lag-1 autocorrelation
    x1 = Xc[:, :-1]; x2 = Xc[:, 1:]
    num = (x1 * x2).sum(axis=1)
    den = np.sqrt((x1 * x1).sum(axis=1) * (x2 * x2).sum(axis=1)) + 1e-8
    f[:, 6] = num / den                             # autocorr lag 1
    return f

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # Compute features on all training data
    F = compute_features(X)          # (n, 7)
    n, d = F.shape

    # Normalize features (z-score)
    f_mean = F.mean(axis=0).astype(np.float32)
    f_std = F.std(axis=0).astype(np.float32)
    f_std[f_std == 0] = 1.0
    Z = ((F - f_mean) / f_std).astype(np.float32)

    # Linear model (logistic regression)
    W = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            g = softmax_grad(z @ W + b, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Write weights.bin: magic, d, C, f_mean[d], f_std[d], W[d*C], b[C]
    magic = 0x53544C31  # 'STL1'
    out = struct.pack("<3i", magic, d, C)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x53544C31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (d != 7 || C != 2) { fprintf(stderr, "unexpected feature dim or classes\n"); return 3; }
    long expected = 12 + 4L * d * 2 + 4L * d * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *f_mean = (const float *)(hd + 3);
    const float *f_std = f_mean + d;
    const float *W = f_std + d;
    const float *b = W + (long)d * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[7], znorm[7], score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // compute features
        float sum = 0.0f, sum2 = 0.0f;
        float maxv = -1e9f, minv = 1e9f;
        for (int j = 0; j < 64; j++) {
            float v = (float)xi[j];
            sum += v;
            if (v > maxv) maxv = v;
            if (v < minv) minv = v;
        }
        float mean = sum / 64.0f;
        for (int j = 0; j < 64; j++) {
            float v = (float)xi[j] - mean;
            sum2 += v * v;
        }
        float std = sqrtf(sum2 / 64.0f);
        feat[0] = mean;
        feat[1] = std;
        feat[2] = maxv;
        feat[3] = minv;

        float maxdiff = 0.0f;
        for (int j = 1; j < 64; j++) {
            float diff = fabsf((float)xi[j] - (float)xi[j-1]);
            if (diff > maxdiff) maxdiff = diff;
        }
        feat[4] = maxdiff;

        int zero_cross = 0;
        for (int j = 1; j < 64; j++) {
            float v1 = (float)xi[j-1] - mean;
            float v2 = (float)xi[j] - mean;
            if (v1 * v2 < 0.0f) zero_cross++;
        }
        feat[5] = (float)zero_cross;

        float num = 0.0f, den1 = 0.0f, den2 = 0.0f;
        for (int j = 1; j < 64; j++) {
            float v1 = (float)xi[j-1] - mean;
            float v2 = (float)xi[j] - mean;
            num += v1 * v2;
            den1 += v1 * v1;
            den2 += v2 * v2;
        }
        feat[6] = (den1 * den2 > 0.0f) ? num / sqrtf(den1 * den2) : 0.0f;

        // normalize
        for (int j = 0; j < d; j++) {
            znorm[j] = (feat[j] - f_mean[j]) / f_std[j];
        }

        // linear scores
        for (int c = 0; c < C; c++) {
            float s = b[c];
            for (int j = 0; j < d; j++) {
                s += znorm[j] * W[(long)j * C + c];
            }
            score[c] = s;
        }

        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```