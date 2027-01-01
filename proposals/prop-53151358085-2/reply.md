```hypothesis
Family: acffeat (autocorrelation features + logistic regression).
Why: The input windows are quantized noisy sinusoids; their autocorrelation function (ACF) is a cosine whose frequency, amplitude and phase characterize the sinusoid. The three anomaly types (spike, level shift, frequency change) each distort the ACF in a distinct, low-dimensional way: spikes raise the noise floor, level shifts affect only the mean, frequency changes warp the cosine shape. Twelve features (mean, variance, ACF lags 1–10) capture this structure far more compactly than per-byte lookup tables, so a logistic regressor on these features should exceed label-linear accuracy at a fraction of the inference cost.
Failure mode: If the ACF distortion from anomalies is too subtle compared to quantization noise, or if the sinusoid frequency varies widely in normal data, the 12 features may not separate classes better than the 64-byte linear model.
```
```python
import json, math, struct, sys

import numpy as np

SEED = 1
TUNING_FRAC = 0.2
L2_CANDIDATES = [0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
MAX_EPOCHS = 200
BATCH = 64
LR = 0.01
N_FEAT = 12  # mean, var, acf[1..10]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(X_bytes):
    n = X_bytes.shape[0]
    X = X_bytes.astype(np.float32)
    mean = X.mean(axis=1)
    Xc = X - mean[:, None]
    var = (Xc * Xc).mean(axis=1)
    var = np.maximum(var, 1e-6)
    feats = np.zeros((n, N_FEAT), dtype=np.float32)
    feats[:, 0] = mean
    feats[:, 1] = var
    for lag in range(1, 11):
        num = (Xc[:, :-lag] * Xc[:, lag:]).sum(axis=1)
        den = (Xc * Xc).sum(axis=1)
        feats[:, 1 + lag] = num / den
    return feats


def train_logreg(X, y, C, l2, max_epochs, batch, lr, seed):
    n, d = X.shape
    rng = np.random.default_rng(seed)
    W = rng.normal(0, 0.01, (d, C)).astype(np.float32)
    b = np.zeros(C, np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for i in range(0, n, batch):
            idx = order[i:i + batch]
            xb, yb = X[idx], y[idx]
            logits = xb @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            grad_W = (xb.T @ probs) / len(yb) + l2 * W
            grad_b = probs.mean(axis=0)
            t += 1
            mW = 0.9 * mW + 0.1 * grad_W
            vW = 0.999 * vW + 0.001 * grad_W * grad_W
            mb = 0.9 * mb + 0.1 * grad_b
            vb = 0.999 * vb + 0.001 * grad_b * grad_b
            mW_hat = mW / (1 - 0.9 ** t)
            vW_hat = vW / (1 - 0.999 ** t)
            mb_hat = mb / (1 - 0.9 ** t)
            vb_hat = vb / (1 - 0.999 ** t)
            W -= lr * mW_hat / (np.sqrt(vW_hat) + 1e-8)
            b -= lr * mb_hat / (np.sqrt(vb_hat) + 1e-8)
    return W, b


def accuracy(W, b, X, y):
    logits = X @ W + b
    pred = logits.argmax(axis=1)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]

    feats = compute_features(X_bytes)

    n_tune = int(n * TUNING_FRAC)
    n_train = n - n_tune
    X_train, X_tune = feats[:n_train], feats[n_train:]
    y_train, y_tune = y[:n_train], y[n_train:]

    f_mean = X_train.mean(axis=0)
    f_std = X_train.std(axis=0)
    f_std = np.maximum(f_std, 1e-6)
    X_train_n = (X_train - f_mean) / f_std
    X_tune_n = (X_tune - f_mean) / f_std

    best_l2, best_acc = None, -1.0
    best_W, best_b = None, None
    for l2 in L2_CANDIDATES:
        W, b = train_logreg(X_train_n, y_train, C, l2, MAX_EPOCHS, BATCH, LR, SEED)
        acc = accuracy(W, b, X_tune_n, y_tune)
        if acc > best_acc:
            best_acc = acc
            best_l2 = l2
            best_W, best_b = W.copy(), b.copy()

    X_all_n = (feats - f_mean) / f_std
    W, b = train_logreg(X_all_n, y, C, best_l2, MAX_EPOCHS, BATCH, LR, SEED)

    magic = 0x41434631  # "ACF1"
    out = struct.pack("<3i", magic, N_FEAT, C)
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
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
    if (nw < 12 || hd[0] != 0x41434631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F != 12 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12 + (long)(F + F + F*C + C) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *f_mean = (const float *)(hd + 3);
    const float *f_std = f_mean + F;
    const float *W = f_std + F;
    const float *b = W + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[12], scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        float sum = 0.0f;
        for (int j = 0; j < 64; j++) sum += (float)xi[j];
        float mean = sum / 64.0f;

        float xc[64];
        float var = 0.0f;
        for (int j = 0; j < 64; j++) {
            xc[j] = (float)xi[j] - mean;
            var += xc[j] * xc[j];
        }
        var /= 64.0f;
        if (var < 1e-6f) var = 1e-6f;

        feat[0] = mean;
        feat[1] = var;
        for (int lag = 1; lag <= 10; lag++) {
            float num = 0.0f;
            for (int j = 0; j < 64 - lag; j++) num += xc[j] * xc[j + lag];
            feat[1 + lag] = num / (var * 64.0f);
        }

        for (int f = 0; f < F; f++) feat[f] = (feat[f] - f_mean[f]) / f_std[f];

        for (int c = 0; c < C; c++) {
            float s = b[c];
            for (int f = 0; f < F; f++) s += feat[f] * W[f * C + c];
            scores[c] = s;
        }

        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```