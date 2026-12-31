```hypothesis
Family: label-feat-linear (handcrafted features + linear model).
Why: The anomalies (spike, level shift, frequency change) are global or local signal properties that are poorly captured by per-position one-hot linear models. Nine engineered features (mean, variance, min, max, max|diff|, zero-crossings, max|diff2|, lag-1 autocorrelation, sum of squared diffs) directly target these distortions. A linear model on these normalized features is tiny, extremely fast, and should outperform label-linear on this task.
Failure: If dev accuracy does not exceed label-linear by at least 1% (absolute), the features are insufficient.
```

```python
"""label-feat-linear: handcrafted features + linear model for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 64, 600000, 100
MAGIC = 0x46454154  # "FEAT"
NFEAT = 9
NCLASSES = 2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, NFEAT), dtype=np.float64)
    x = X.astype(np.float64)
    # mean, var, min, max
    f[:, 0] = x.mean(axis=1)
    f[:, 1] = x.var(axis=1)
    f[:, 2] = x.min(axis=1)
    f[:, 3] = x.max(axis=1)
    # first differences
    diff = x[:, 1:] - x[:, :-1]  # (n, 63)
    f[:, 4] = np.abs(diff).max(axis=1)  # max |diff|
    # zero crossings of diff
    sign = np.sign(diff)
    zc = ((sign[:, 1:] * sign[:, :-1]) < 0).sum(axis=1)
    f[:, 5] = zc
    # second differences
    diff2 = diff[:, 1:] - diff[:, :-1]  # (n, 62)
    f[:, 6] = np.abs(diff2).max(axis=1)  # max |diff2|
    # lag-1 autocorrelation
    xm = x - x.mean(axis=1, keepdims=True)
    num = (xm[:, :-1] * xm[:, 1:]).sum(axis=1)
    den = (xm * xm).sum(axis=1)
    f[:, 7] = np.where(den > 0, num / den, 0.0)
    # sum of squared first differences
    f[:, 8] = (diff * diff).sum(axis=1)
    return f


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == NCLASSES
    rng = np.random.default_rng(SEED)

    # feature extraction and normalization
    F = extract_features(X)  # (n, 9)
    f_mean = F.mean(axis=0)
    f_std = F.std(axis=0)
    f_std[f_std == 0] = 1.0
    Z = ((F - f_mean) / f_std).astype(np.float32)  # (n, 9)
    n, k = Z.shape
    assert k == NFEAT

    # linear model: W (9, 2), b (2,)
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, y_idx):
        # logits: (batch, C)
        max_logit = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logit)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_idx)), y_idx] -= 1.0
        return (probs / len(y_idx)).astype(np.float32)

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights.bin
    # header: magic, nfeat, nclasses
    # then per-feature mean, std (float32 each)
    # then W (nfeat * nclasses) row-major, then b (nclasses)
    out = struct.pack("<3i", MAGIC, NFEAT, NCLASSES)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-feat-linear inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1). */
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
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x46454154) { fprintf(stderr, "bad magic\n"); return 3; }
    int nfeat = (int)hd[1], nclass = (int)hd[2];
    if (nfeat != 9 || nclass != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t expected = 12 + (size_t)nfeat * 2 * 4 + (size_t)nfeat * nclass * 4 + (size_t)nclass * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *fmean = (const float *)(hd + 3);
    const float *fstd = fmean + nfeat;
    const float *W = fstd + nfeat;
    const float *b = W + (size_t)nfeat * nclass;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[9];
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        /* compute features */
        int sum = 0, sum2 = 0;
        int minv = 255, maxv = 0;
        for (int j = 0; j < 64; j++) {
            int v = xi[j];
            sum += v;
            sum2 += v * v;
            if (v < minv) minv = v;
            if (v > maxv) maxv = v;
        }
        float mean = sum / 64.0f;
        feat[0] = mean;
        feat[1] = (sum2 / 64.0f) - mean * mean; /* variance */
        feat[2] = (float)minv;
        feat[3] = (float)maxv;

        int diff[63];
        int max_abs_diff = 0;
        for (int j = 0; j < 63; j++) {
            int d = xi[j + 1] - xi[j];
            diff[j] = d;
            int ad = d >= 0 ? d : -d;
            if (ad > max_abs_diff) max_abs_diff = ad;
        }
        feat[4] = (float)max_abs_diff;

        int zero_cross = 0;
        for (int j = 1; j < 63; j++) {
            if (diff[j] * diff[j - 1] < 0) zero_cross++;
        }
        feat[5] = (float)zero_cross;

        int max_abs_diff2 = 0;
        for (int j = 0; j < 62; j++) {
            int d2 = diff[j + 1] - diff[j];
            int ad2 = d2 >= 0 ? d2 : -d2;
            if (ad2 > max_abs_diff2) max_abs_diff2 = ad2;
        }
        feat[6] = (float)max_abs_diff2;

        /* lag-1 autocorrelation */
        float num = 0.0f, den = 0.0f;
        for (int j = 0; j < 63; j++) {
            float dm1 = xi[j] - mean;
            float dm2 = xi[j + 1] - mean;
            num += dm1 * dm2;
            den += dm1 * dm1;
        }
        feat[7] = (den > 0.0f) ? num / den : 0.0f;

        /* sum of squared first differences */
        float sqsum = 0.0f;
        for (int j = 0; j < 63; j++) {
            float d = (float)diff[j];
            sqsum += d * d;
        }
        feat[8] = sqsum;

        /* normalize */
        for (int j = 0; j < 9; j++) {
            if (fstd[j] > 0.0f) feat[j] = (feat[j] - fmean[j]) / fstd[j];
            else feat[j] = 0.0f;
        }

        /* linear classification */
        float score0 = b[0], score1 = b[1];
        for (int j = 0; j < 9; j++) {
            score0 += feat[j] * W[j * 2 + 0];
            score1 += feat[j] * W[j * 2 + 1];
        }
        out_byte = (score1 > score0) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```