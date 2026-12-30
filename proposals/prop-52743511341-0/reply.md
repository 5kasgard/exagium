```hypothesis
Family: label-anomfeat (linear model on 8 hand-crafted anomaly features).
Why: The three anomaly types (spike, level shift, frequency change) produce strong signals in simple statistics: mean, std, max abs diff, zero-crossing rate, and lag-1 autocorrelation. A linear model on these 8 features should separate classes better than 64 raw ordinal features, while being far cheaper to compute.
Failure: Dev accuracy not above label-linear (unknown but expected ~90%) or CPU cost per item not lower than label-linear.
```
```python
"""label-anomfeat: linear model on hand-crafted anomaly features.
python3 -s -P train.py card.json train.in train.key weights.bin
Features (8): mean, std, max, min, max|diff|, zero-crossings, mean diff, lag-1 autocorr.
Trains logistic regression with L2=1e-4, Adam lr=0.1, epochs tuned on last 20% of train.in."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.1, 1e-4, 64, 600000, 200
VAL_FRAC = 0.2  # last 20% for tuning


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def to_float(rec):
    """Inverse quantization: (byte/255)*8 - 4 -> float."""
    return (np.frombuffer(rec, dtype=np.uint8).astype(np.float32) / 255.0 * 8.0) - 4.0


def featurize(x):  # x: (n, 64) float32
    n = x.shape[0]
    f = np.zeros((n, 8), dtype=np.float32)
    f[:, 0] = x.mean(axis=1)                       # mean
    f[:, 1] = x.std(axis=1)                        # std
    f[:, 2] = x.max(axis=1)                        # max
    f[:, 3] = x.min(axis=1)                        # min
    d = np.diff(x, axis=1)                         # (n, 63)
    f[:, 4] = np.abs(d).max(axis=1)                # max |diff|
    # zero crossings in diff
    s = np.sign(d)
    zc = ((s[:, :-1] * s[:, 1:]) < 0).sum(axis=1)  # sign changes
    f[:, 5] = zc.astype(np.float32)
    f[:, 6] = d.mean(axis=1)                       # mean diff
    # lag-1 autocorrelation of x
    xm = x - x.mean(axis=1, keepdims=True)
    num = (xm[:, :-1] * xm[:, 1:]).sum(axis=1)
    den = (xm * xm).sum(axis=1) + 1e-8
    f[:, 7] = num / den
    return f


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def train_logreg(X, y, epochs, lr, l2, batch, rng):
    n, d = X.shape
    w = rng.normal(0, 0.01, d).astype(np.float32)
    b = np.float32(0.0)
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_b, v_b = np.float32(0.0), np.float32(0.0)
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            xb, yb = X[idx], y[idx]
            z = xb @ w + b
            p = sigmoid(z)
            grad = (p - yb)[:, None] * xb  # (batch, d)
            g_w = grad.mean(axis=0) + l2 * w
            g_b = (p - yb).mean()
            t += 1
            m_w = 0.9 * m_w + 0.1 * g_w
            v_w = 0.999 * v_w + 0.001 * g_w * g_w
            m_b = 0.9 * m_b + 0.1 * g_b
            v_b = 0.999 * v_b + 0.001 * g_b * g_b
            w -= lr * (m_w / (1 - 0.9 ** t)) / (np.sqrt(v_w / (1 - 0.999 ** t)) + 1e-8)
            b -= lr * (m_b / (1 - 0.9 ** t)) / (np.sqrt(v_b / (1 - 0.999 ** t)) + 1e-8)
    return w, b


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64
    X_raw = np.array([to_float(r) for r in records(sys.argv[2])], dtype=np.float32)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float32)
    n = X_raw.shape[0]
    val_n = int(n * VAL_FRAC)
    train_n = n - val_n

    # Featurize all
    F = featurize(X_raw)

    # Normalize on train split
    mu = F[:train_n].mean(axis=0)
    sd = F[:train_n].std(axis=0)
    sd[sd == 0] = 1.0
    F = (F - mu) / sd

    # Split
    F_tr, F_val = F[:train_n], F[train_n:]
    y_tr, y_val = y[:train_n], y[train_n:]

    rng = np.random.default_rng(SEED)

    # Grid search epochs on validation
    best_epoch, best_acc = 1, -1.0
    for ep in range(1, MAX_EPOCHS + 1):
        w, b = train_logreg(F_tr, y_tr, ep, LR, L2, BATCH, rng)
        pred = (F_val @ w + b) > 0
        acc = (pred == (y_val > 0.5)).mean()
        if acc > best_acc:
            best_acc, best_epoch = acc, ep

    # Retrain on all data with best_epoch
    mu_all = F.mean(axis=0)
    sd_all = F.std(axis=0)
    sd_all[sd_all == 0] = 1.0
    F_all = (F - mu_all) / sd_all
    w, b = train_logreg(F_all, y, best_epoch, LR, L2, BATCH, rng)

    # Write weights.bin: magic, num_features, mu[8], sd[8], w[8], b
    magic = 0x414E4F4D  # 'ANOM'
    out = struct.pack("<2i", magic, 8)
    out += mu_all.astype("<f4").tobytes()
    out += sd_all.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-anomfeat infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1). */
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
    if (nw != 4 + 4 + 8*4 + 8*4 + 8*4 + 4) { fprintf(stderr, "bad weights size %ld\n", nw); return 3; }
    uint32_t *hdr = (uint32_t *)wb;
    if (hdr[0] != 0x414E4F4D || hdr[1] != 8) { fprintf(stderr, "bad weights header\n"); return 3; }
    float *mu = (float *)(wb + 8);
    float *sd = mu + 8;
    float *w  = sd + 8;
    float b   = *((float *)(wb + 8 + 8*4 + 8*4 + 8*4));

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[8], xf[64], diff[63];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        /* dequantize */
        for (int j = 0; j < 64; j++) xf[j] = xi[j] / 255.0f * 8.0f - 4.0f;

        /* features */
        float sum = 0, sum2 = 0, maxv = -1e9, minv = 1e9;
        for (int j = 0; j < 64; j++) {
            float v = xf[j];
            sum += v; sum2 += v*v;
            if (v > maxv) maxv = v;
            if (v < minv) minv = v;
        }
        float mean = sum / 64.0f;
        float std = sqrtf(sum2/64.0f - mean*mean);
        feat[0] = mean; feat[1] = std; feat[2] = maxv; feat[3] = minv;

        float maxdiff = 0, meandiff = 0;
        for (int j = 0; j < 63; j++) {
            diff[j] = xf[j+1] - xf[j];
            float ad = fabsf(diff[j]);
            if (ad > maxdiff) maxdiff = ad;
            meandiff += diff[j];
        }
        feat[4] = maxdiff;
        feat[6] = meandiff / 63.0f;

        int zc = 0;
        for (int j = 0; j < 62; j++)
            if (diff[j] * diff[j+1] < 0) zc++;
        feat[5] = (float)zc;

        float num = 0, den = 0;
        for (int j = 0; j < 63; j++) {
            float dm1 = xf[j] - mean;
            float dm2 = xf[j+1] - mean;
            num += dm1 * dm2;
            den += dm1 * dm1;
        }
        den += xf[63] - mean; den *= (xf[63] - mean); // actually den = sum (x-mean)^2
        den = 0; for (int j=0;j<64;j++) { float d=xf[j]-mean; den+=d*d; }
        feat[7] = (den > 1e-8f) ? num / den : 0.0f;

        /* normalize */
        for (int j = 0; j < 8; j++) feat[j] = (feat[j] - mu[j]) / sd[j];

        /* linear score */
        float score = b;
        for (int j = 0; j < 8; j++) score += feat[j] * w[j];
        unsigned char cls = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```