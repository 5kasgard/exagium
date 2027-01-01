```hypothesis
Family: label-sinusoid. Normal windows are noisy sinusoids; anomalies are spikes, level shifts, or frequency changes. Train extracts 16 features (mean, std, max 1st/2nd diff, autocorr@8/16, zero-crossings, min/max/range, skew, kurtosis, DCT[1:4]) from label=0 windows, standardizes them, and fits logistic regression. Inference computes features in ~1K ops. Beats label-linear by capturing sinusoidal invariants; fails if normal sinusoids vary too widely in frequency/phase or anomalies don't manifest in these statistics.
```
```python
import json, math, struct, sys

import numpy as np

SEED = 1
N_FEATURES = 16
L2 = 1e-4
LR = 3e-3
BATCH = 64
MAX_EPOCHS = 100
SAMPLES = 600000


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):
    n = X.shape[0]
    f = np.zeros((n, N_FEATURES), dtype=np.float32)
    x = X.astype(np.float32)
    xc = x - x.mean(axis=1, keepdims=True)

    f[:, 0] = x.mean(axis=1)
    f[:, 1] = x.std(axis=1)
    f[:, 2] = np.abs(np.diff(x, axis=1)).max(axis=1)
    f[:, 3] = np.abs(np.diff(x, n=2, axis=1)).max(axis=1)

    for lag, idx in [(8, 4), (16, 5)]:
        if lag < 64:
            num = (xc[:, :-lag] * xc[:, lag:]).mean(axis=1)
            den = x.var(axis=1) + 1e-6
            f[:, idx] = num / den

    signs = np.sign(xc)
    signs[signs == 0] = 1
    f[:, 6] = (signs[:, :-1] * signs[:, 1:] < 0).sum(axis=1).astype(np.float32)

    f[:, 7] = x.min(axis=1)
    f[:, 8] = x.max(axis=1)
    f[:, 9] = f[:, 8] - f[:, 7]

    m3 = (xc ** 3).mean(axis=1)
    f[:, 10] = m3 / (x.std(axis=1) ** 3 + 1e-6)

    m4 = (xc ** 4).mean(axis=1)
    f[:, 11] = m4 / (x.std(axis=1) ** 4 + 1e-6) - 3.0

    N = 64
    scale = math.sqrt(2.0 / N)
    for k in range(1, 5):
        coeffs = np.cos(np.pi / N * (np.arange(N) + 0.5) * k)
        f[:, 12 + k - 1] = (x * coeffs).sum(axis=1) * scale
    return f


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]

    F = extract_features(X)
    n, d = F.shape
    assert d == N_FEATURES

    normal = (y == 0)
    means = F[normal].mean(axis=0)
    stds = F[normal].std(axis=0)
    stds[stds == 0] = 1.0
    F_norm = (F - means) / stds

    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(min(MAX_EPOCHS, int(math.ceil(SAMPLES / n)))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = F_norm[idx], y[idx]
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    out = struct.pack("<3I", 0x53494E53, N_FEATURES, C)
    out += means.astype("<f4").tobytes()
    out += stds.astype("<f4").tobytes()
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
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hdr = (uint32_t *)wb;
    if (hdr[0] != 0x53494E53) { fprintf(stderr, "bad magic\n"); return 3; }
    int nfeat = hdr[1], nclass = hdr[2];
    if (nfeat != 16 || nclass != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    int expected = 12 + 16*4*2 + 16*4*2 + 2*4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %d\n", nw, expected); return 3; }
    const float *means = (const float *)(hdr + 3);
    const float *stds = means + 16;
    const float *W = stds + 16;
    const float *b = W + 32;

    float dct[4][64];
    for (int k = 0; k < 4; k++) {
        for (int n = 0; n < 64; n++) {
            dct[k][n] = cosf(M_PI / 64.0f * (n + 0.5f) * (k + 1));
        }
    }
    const float dct_scale = sqrtf(2.0f / 64.0f);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16], scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];

        float sum = 0;
        for (int j = 0; j < 64; j++) sum += xf[j];
        float mean = sum / 64.0f;
        feat[0] = mean;

        float var = 0;
        for (int j = 0; j < 64; j++) { float d = xf[j] - mean; var += d * d; }
        var /= 64.0f;
        float std = sqrtf(var);
        feat[1] = std;

        float max_d1 = 0;
        for (int j = 0; j < 63; j++) {
            float d = fabsf(xf[j+1] - xf[j]);
            if (d > max_d1) max_d1 = d;
        }
        feat[2] = max_d1;

        float max_d2 = 0;
        for (int j = 0; j < 62; j++) {
            float d = fabsf(xf[j+2] - 2*xf[j+1] + xf[j]);
            if (d > max_d2) max_d2 = d;
        }
        feat[3] = max_d2;

        float ac8_num = 0;
        for (int j = 0; j < 56; j++) ac8_num += (xf[j] - mean) * (xf[j+8] - mean);
        feat[4] = ac8_num / 56.0f / (var + 1e-6f);

        float ac16_num = 0;
        for (int j = 0; j < 48; j++) ac16_num += (xf[j] - mean) * (xf[j+16] - mean);
        feat[5] = ac16_num / 48.0f / (var + 1e-6f);

        int crossings = 0;
        float prev = xf[0] - mean;
        if (prev == 0) prev = 1;
        for (int j = 1; j < 64; j++) {
            float cur = xf[j] - mean;
            if (cur == 0) cur = 1;
            if (prev * cur < 0) crossings++;
            prev = cur;
        }
        feat[6] = (float)crossings;

        float minv = xf[0], maxv = xf[0];
        for (int j = 1; j < 64; j++) {
            if (xf[j] < minv) minv = xf[j];
            if (xf[j] > maxv) maxv = xf[j];
        }
        feat[7] = minv;
        feat[8] = maxv;
        feat[9] = maxv - minv;

        float m3 = 0;
        for (int j = 0; j < 64; j++) {
            float d = xf[j] - mean;
            m3 += d * d * d;
        }
        m3 /= 64.0f;
        feat[10] = m3 / (std * std * std + 1e-6f);

        float m4 = 0;
        for (int j = 0; j < 64; j++) {
            float d = xf[j] - mean;
            m4 += d * d * d * d;
        }
        m4 /= 64.0f;
        feat[11] = m4 / (std * std * std * std + 1e-6f) - 3.0f;

        for (int k = 0; k < 4; k++) {
            float acc = 0;
            for (int j = 0; j < 64; j++) acc += xf[j] * dct[k][j];
            feat[12 + k] = acc * dct_scale;
        }

        for (int j = 0; j < 16; j++) feat[j] = (feat[j] - means[j]) / stds[j];

        scores[0] = b[0];
        scores[1] = b[1];
        for (int j = 0; j < 16; j++) {
            scores[0] += feat[j] * W[j];
            scores[1] += feat[j] * W[16 + j];
        }

        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```