```hypothesis
Family: label-dftlin (DFT-linear). Computes 25 handcrafted features per 64-sample window: mean, std, max, min, max |1st diff|, max |2nd diff|, DFT magnitude² at 16 non-DC frequencies, autocorrelation at lags 1&2, zero-crossing rate. Trains a linear (logistic regression) model on these features. Anomalies (spike, level shift, frequency change) strongly affect spectral/temporal statistics, so a linear model on these features should surpass the per-byte linear baseline. Failure: dev accuracy ≤ label-linear.
```

```python
"""label-dftlin: linear model on 25 handcrafted features (time + spectral)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x414E4F4D  # "MONA"
N_FEATS = 25
N_CLASSES = 2
N = 64
K_DFT = 16  # DFT bins 1..16


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(X_uint8):  # X_uint8: (n, 64) uint8 -> (n, 25) float32
    n = X_uint8.shape[0]
    # convert to float32 in [-4, 4]
    X = (X_uint8.astype(np.float32) * (8.0 / 255.0) - 4.0)  # (n, 64)

    # precompute DFT cos/sin tables (float32)
    cos_tbl = np.zeros((K_DFT, N), dtype=np.float32)
    sin_tbl = np.zeros((K_DFT, N), dtype=np.float32)
    for k in range(1, K_DFT + 1):
        for t in range(N):
            ang = -2.0 * np.pi * k * t / N
            cos_tbl[k - 1, t] = np.cos(ang)
            sin_tbl[k - 1, t] = np.sin(ang)

    feats = np.empty((n, N_FEATS), dtype=np.float32)
    col = 0

    # 1: mean
    feats[:, col] = X.mean(axis=1); col += 1
    # 2: std
    feats[:, col] = X.std(axis=1); col += 1
    # 3: max
    feats[:, col] = X.max(axis=1); col += 1
    # 4: min
    feats[:, col] = X.min(axis=1); col += 1

    # 5: max |1st diff|
    diff1 = np.diff(X, axis=1)
    feats[:, col] = np.abs(diff1).max(axis=1); col += 1
    # 6: max |2nd diff|
    diff2 = np.diff(X, n=2, axis=1)
    feats[:, col] = np.abs(diff2).max(axis=1); col += 1

    # 7-22: DFT magnitude^2 at bins 1..16
    # real = X @ cos_tbl.T, imag = X @ sin_tbl.T
    real = X @ cos_tbl.T  # (n, 16)
    imag = X @ sin_tbl.T
    mag2 = real * real + imag * imag
    feats[:, col:col + 16] = mag2
    col += 16

    # 23: autocorr lag1, 24: autocorr lag2
    # normalize by variance (with epsilon)
    var = X.var(axis=1) + 1e-8
    feats[:, col] = (X[:, :-1] * X[:, 1:]).mean(axis=1) / var; col += 1
    feats[:, col] = (X[:, :-2] * X[:, 2:]).mean(axis=1) / var; col += 1

    # 25: zero-crossing rate (after removing mean)
    centered = X - X.mean(axis=1, keepdims=True)
    zc = ((centered[:, :-1] * centered[:, 1:]) < 0).sum(axis=1).astype(np.float32) / 63.0
    feats[:, col] = zc; col += 1

    assert col == N_FEATS
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == N_CLASSES

    Z = compute_features(X_bytes)  # (n, 25) float32
    n, d = Z.shape
    assert d == N_FEATS

    rng = np.random.default_rng(SEED)
    # linear model: W (d, C), b (C)
    W = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # softmax gradient
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)  # (batch, C)

            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)

            t += 1
            for i, (p, gr) in enumerate(zip(params, [grad_W, grad_b])):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights.bin
    # format: magic, n_feats, H=0, n_classes, then W (d*C float32), b (C float32)
    out = struct.pack("<4i", MAGIC, N_FEATS, 0, N_CLASSES)
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-dftlin inference: ./infer weights.bin in.rec N */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define N 64
#define K_DFT 16
#define N_FEATS 25
#define N_CLASSES 2
#define MAGIC 0x414E4F4D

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
    long nw, nx = 0, N_items = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != MAGIC) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_feats = hd[1], H = hd[2], C = hd[3];
    if (n_feats != N_FEATS || H != 0 || C != N_CLASSES) { fprintf(stderr, "bad weights header\n"); return 3; }
    long expected = 16 + 4L * (n_feats * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W = (const float *)(hd + 4);
    const float *b = W + n_feats * C;

    unsigned char *x = N_items ? slurp(argv[2], &nx) : NULL;

    /* precompute DFT cos/sin tables (float) */
    float cos_tbl[K_DFT][N], sin_tbl[K_DFT][N];
    for (int k = 1; k <= K_DFT; k++) {
        for (int t = 0; t < N; t++) {
            float ang = -2.0f * 3.14159265358979323846f * k * t / N;
            cos_tbl[k-1][t] = cosf(ang);
            sin_tbl[k-1][t] = sinf(ang);
        }
    }

    float feat[N_FEATS];
    float scores[N_CLASSES];

    for (long i = 0; i < N_items; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != N) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, N); return 3; }

        /* convert to float in [-4,4] */
        float vals[N];
        for (int j = 0; j < N; j++) vals[j] = xi[j] * (8.0f / 255.0f) - 4.0f;

        /* 1: mean */
        float mean = 0.0f;
        for (int j = 0; j < N; j++) mean += vals[j];
        mean /= N;
        feat[0] = mean;

        /* 2: std */
        float var = 0.0f;
        for (int j = 0; j < N; j++) { float d = vals[j] - mean; var += d * d; }
        var /= N;
        feat[1] = sqrtf(var + 1e-8f);

        /* 3: max, 4: min */
        float vmax = vals[0], vmin = vals[0];
        for (int j = 1; j < N; j++) {
            if (vals[j] > vmax) vmax = vals[j];
            if (vals[j] < vmin) vmin = vals[j];
        }
        feat[2] = vmax; feat[3] = vmin;

        /* 5: max |1st diff|, 6: max |2nd diff| */
        float max_d1 = 0.0f, max_d2 = 0.0f;
        for (int j = 0; j < N - 1; j++) {
            float d = fabsf(vals[j+1] - vals[j]);
            if (d > max_d1) max_d1 = d;
        }
        for (int j = 0; j < N - 2; j++) {
            float d = fabsf(vals[j+2] - 2.0f * vals[j+1] + vals[j]);
            if (d > max_d2) max_d2 = d;
        }
        feat[4] = max_d1; feat[5] = max_d2;

        /* 7-22: DFT magnitude^2 at bins 1..16 */
        for (int kk = 0; kk < K_DFT; kk++) {
            float real = 0.0f, imag = 0.0f;
            for (int j = 0; j < N; j++) {
                real += vals[j] * cos_tbl[kk][j];
                imag += vals[j] * sin_tbl[kk][j];
            }
            feat[6 + kk] = real * real + imag * imag;
        }

        /* 23: autocorr lag1, 24: autocorr lag2 */
        float ac1 = 0.0f, ac2 = 0.0f;
        for (int j = 0; j < N - 1; j++) ac1 += vals[j] * vals[j+1];
        for (int j = 0; j < N - 2; j++) ac2 += vals[j] * vals[j+2];
        ac1 /= (N - 1); ac2 /= (N - 2);
        feat[22] = ac1 / var; feat[23] = ac2 / var;

        /* 25: zero-crossing rate */
        int zc = 0;
        for (int j = 0; j < N - 1; j++) {
            float c1 = vals[j] - mean;
            float c2 = vals[j+1] - mean;
            if (c1 * c2 < 0.0f) zc++;
        }
        feat[24] = zc / 63.0f;

        /* linear scores */
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int f = 0; f < N_FEATS; f++) {
            float xf = feat[f];
            for (int c = 0; c < C; c++) scores[c] += xf * W[f * C + c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```