```hypothesis
Family: label-feat-linear. A linear model on 6 handcrafted time-series features (mean, std, min, max, max absolute first difference, zero crossings of detrended signal). These features directly target the three anomaly types (spike, level shift, frequency change) and reduce the input from 64 bytes to 6 floats, so inference is much faster. If dev accuracy does not beat label-linear, the feature set is insufficient for the noise level.
```
```python
"""label-feat-linear: linear model on 6 handcrafted features for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x46454C31  # 'FEL1'
N_FEAT = 6
N_CLASSES = 2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, N_FEAT), dtype=np.float32)
    x = X.astype(np.float32)
    f[:, 0] = x.mean(axis=1)                       # mean
    f[:, 1] = x.std(axis=1)                        # std
    f[:, 2] = x.min(axis=1)                        # min
    f[:, 3] = x.max(axis=1)                        # max
    diff = np.abs(np.diff(x, axis=1))
    f[:, 4] = diff.max(axis=1)                     # max absolute first difference
    # zero crossings of detrended signal
    x_detrended = x - f[:, 0:1]
    sign = np.sign(x_detrended)
    zero_cross = ((sign[:, :-1] * sign[:, 1:]) < 0).sum(axis=1)
    f[:, 5] = zero_cross.astype(np.float32)
    return f


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # feature extraction
    F = compute_features(X)  # (n, 6)
    # normalize features using training statistics
    feat_mean = F.mean(axis=0)
    feat_std = F.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    Z = (F - feat_mean) / feat_std  # (n, 6)

    rng = np.random.default_rng(SEED)
    # linear model: W (6,2), b (2)
    W = (rng.uniform(-1, 1, (N_FEAT, N_CLASSES)) * math.sqrt(6.0 / N_FEAT)).astype(np.float32)
    b = np.zeros(N_CLASSES, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights: magic, n_feat, n_classes, feat_mean[6], feat_std[6], W[6*2], b[2]
    out = struct.pack("<3i", MAGIC, N_FEAT, N_CLASSES)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hdr = (int32_t *)wbuf;
    if (hdr[0] != 0x46454C31) { fprintf(stderr, "bad magic\n"); return 3; }
    int n_feat = hdr[1], n_classes = hdr[2];
    if (n_feat != 6 || n_classes != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 12 + 6*4 + 6*4 + 6*2*4 + 2*4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *feat_mean = (const float *)(wbuf + 12);
    const float *feat_std  = feat_mean + 6;
    const float *W = feat_std + 6;
    const float *b = W + 6*2;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[6];
    float scores[2];
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // compute features
        float sum = 0.0f, sum2 = 0.0f;
        float minv = 255.0f, maxv = 0.0f;
        float max_diff = 0.0f;
        for (int j = 0; j < 64; j++) {
            float v = (float)xi[j];
            sum += v;
            if (v < minv) minv = v;
            if (v > maxv) maxv = v;
        }
        float mean = sum / 64.0f;
        for (int j = 0; j < 64; j++) {
            float v = (float)xi[j];
            float d = v - mean;
            sum2 += d * d;
        }
        float std = sqrtf(sum2 / 64.0f);
        // max absolute first difference
        for (int j = 1; j < 64; j++) {
            float diff = fabsf((float)xi[j] - (float)xi[j-1]);
            if (diff > max_diff) max_diff = diff;
        }
        // zero crossings of detrended signal
        int zero_cross = 0;
        float prev = (float)xi[0] - mean;
        for (int j = 1; j < 64; j++) {
            float cur = (float)xi[j] - mean;
            if (prev * cur < 0) zero_cross++;
            prev = cur;
        }

        feat[0] = mean;
        feat[1] = std;
        feat[2] = minv;
        feat[3] = maxv;
        feat[4] = max_diff;
        feat[5] = (float)zero_cross;

        // normalize
        for (int f = 0; f < 6; f++) {
            feat[f] = (feat[f] - feat_mean[f]) / feat_std[f];
        }

        // linear model
        for (int c = 0; c < 2; c++) {
            scores[c] = b[c];
            for (int f = 0; f < 6; f++) {
                scores[c] += feat[f] * W[f * 2 + c];
            }
        }
        out_byte = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```