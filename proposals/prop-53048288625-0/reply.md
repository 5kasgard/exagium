```hypothesis
Family: anofeat-ar (AR prediction error features + logistic regression). Normal windows are quantized noisy sinusoids; an AR(4) model captures the sinusoidal dynamics. Anomalies (spikes, level shifts, frequency changes) produce large, structured prediction errors. Eight scalar error features (mean, variance, max, min, max|e|, mean|e|, first, last) fed to a 2-class linear classifier. This exploits the known signal structure, uses minimal parameters (~176 bytes), and should exceed 0.988 accuracy at ~1500 instructions/item. Failure mode: if the sinusoid frequency varies across normal windows, AR coefficients won't generalize.
```
```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
AR_ORDER, N_FEAT, N_CLASSES = 4, 8, 2
MAGIC = 0x4D4F4E41  # "ANOM" little-endian
VERSION = 1


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_ar_coeffs(X, order):
    """X: (n, 64) float32. Return AR coefficients via Yule-Walker on average autocorr."""
    n, T = X.shape
    r = np.zeros(order + 1, dtype=np.float64)
    for k in range(order + 1):
        vals = []
        for i in range(n):
            if T > k:
                vals.append(np.mean(X[i, :-k] * X[i, k:]))
        r[k] = np.mean(vals) if vals else 0.0
    R = np.zeros((order, order), dtype=np.float64)
    for i in range(order):
        for j in range(order):
            R[i, j] = r[abs(i - j)]
    rhs = -r[1:order + 1]
    R.flat[::order + 1] += 1e-6  # regularize
    ar = np.linalg.solve(R, rhs).astype(np.float32)
    return ar


def extract_features(X, ar):
    """X: (n, 64) float32. Return (n, 8) features from AR prediction errors."""
    n, T = X.shape
    order = len(ar)
    feats = np.zeros((n, N_FEAT), dtype=np.float32)
    for i in range(n):
        x = X[i]
        err = x[order:] - (ar[0] * x[order-1:-1] +
                           ar[1] * x[order-2:-2] +
                           ar[2] * x[order-3:-3] +
                           ar[3] * x[order-4:-4])
        ae = np.abs(err)
        feats[i, 0] = err.mean()
        feats[i, 1] = (err * err).mean()
        feats[i, 2] = err.max()
        feats[i, 3] = err.min()
        feats[i, 4] = ae.max()
        feats[i, 5] = ae.mean()
        feats[i, 6] = err[0]
        feats[i, 7] = err[-1]
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == N_CLASSES

    # Dequantize: byte -> (byte/255)*8 - 4
    X = (X_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0

    # AR coefficients from all training data
    ar = compute_ar_coeffs(X, AR_ORDER)

    # Features
    Z = extract_features(X, ar)

    # Standardize features
    feat_mean = Z.mean(axis=0).astype(np.float32)
    feat_std = Z.std(axis=0).astype(np.float32)
    feat_std[feat_std == 0] = 1.0
    Z = (Z - feat_mean) / feat_std

    # Linear model: W (8, 2), b (2,)
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (N_FEAT, C)) * math.sqrt(6.0 / N_FEAT)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    n = Z.shape[0]
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = (probs / len(yy)).astype(np.float32)
            grad_W = z.T @ grad + L2 * W
            grad_b = grad.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, version, ar_order, n_feat, n_classes, ar[4], feat_mean[8], feat_std[8], W[8*2], b[2]
    header = struct.pack("<5I", MAGIC, VERSION, AR_ORDER, N_FEAT, N_CLASSES)
    body = (ar.tobytes() +
            feat_mean.tobytes() +
            feat_std.tobytes() +
            W.astype("<f4").tobytes() +
            b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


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
    uint32_t k = buf[*pos] | (buf[*pos + 1] << 8) | (buf[*pos + 2] << 16) | ((uint32_t)buf[*pos + 3] << 24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, (k >> 8) & 255, (k >> 16) & 255, (k >> 24) & 255};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x4D4F4E41 || hd[1] != 1 || hd[2] != 4 || hd[3] != 8 || hd[4] != 2) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    long expected = 20 + 4*4 + 8*4 + 8*4 + 16*4 + 2*4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    const float *ar = (const float *)(wb + 20);
    const float *feat_mean = ar + 4;
    const float *feat_std = feat_mean + 8;
    const float *W = feat_std + 8;
    const float *b = W + 16;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float xf[64], err[60], feat[8], score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        for (int j = 0; j < 64; j++) xf[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;
        for (int t = 4; t < 64; t++) {
            float pred = ar[0]*xf[t-1] + ar[1]*xf[t-2] + ar[2]*xf[t-3] + ar[3]*xf[t-4];
            err[t-4] = xf[t] - pred;
        }
        float sum = 0, sum2 = 0, maxe = -1e30, mine = 1e30, maxae = 0, sumae = 0;
        for (int t = 0; t < 60; t++) {
            float e = err[t], ae = fabsf(e);
            sum += e; sum2 += e*e;
            if (e > maxe) maxe = e;
            if (e < mine) mine = e;
            if (ae > maxae) maxae = ae;
            sumae += ae;
        }
        feat[0] = sum / 60.0f;
        feat[1] = sum2 / 60.0f;
        feat[2] = maxe;
        feat[3] = mine;
        feat[4] = maxae;
        feat[5] = sumae / 60.0f;
        feat[6] = err[0];
        feat[7] = err[59];
        for (int f = 0; f < 8; f++) feat[f] = (feat[f] - feat_mean[f]) / feat_std[f];
        score[0] = b[0]; score[1] = b[1];
        for (int f = 0; f < 8; f++) {
            float v = feat[f];
            score[0] += v * W[f*2 + 0];
            score[1] += v * W[f*2 + 1];
        }
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```