```hypothesis
Family: tsfeat (time-series handcrafted features + linear classifier). The 64-byte windows are quantized sinusoids; anomalies are spikes, level shifts, and frequency changes. Eight engineered features (mean, variance, 1st/2nd difference stats, max |diff|, lag-1/2 autocorrelation) capture these distortions better than per-byte linear tables. A logistic regression on these 8 features should exceed label-linear accuracy (0.9695) at far lower cost (~500 ops/item). Failure: dev accuracy ≤ 0.97.
```
```python
"""tsfeat: handcrafted time-series features + logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Features (8): mean, variance, mean|diff1|, var(diff1), max|diff1|, mean|diff2|, autocorr1, autocorr2.
Linear classifier: 8 weights per class + bias. Exported as flat float32 arrays."""
import json, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x54534631  # 'TSF1' little-endian
N_FEAT = 8
N_CLASS = 2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, N_FEAT), dtype=np.float32)
    x = X.astype(np.float32)
    # 0: mean
    f[:, 0] = x.mean(axis=1)
    # 1: variance
    f[:, 1] = x.var(axis=1)
    # first differences
    d1 = x[:, 1:] - x[:, :-1]  # (n, 63)
    # 2: mean absolute first diff
    f[:, 2] = np.abs(d1).mean(axis=1)
    # 3: variance of first diff
    f[:, 3] = d1.var(axis=1)
    # 4: max absolute first diff
    f[:, 4] = np.abs(d1).max(axis=1)
    # second differences
    d2 = d1[:, 1:] - d1[:, :-1]  # (n, 62)
    # 5: mean absolute second diff
    f[:, 5] = np.abs(d2).mean(axis=1)
    # 6: autocorrelation lag 1 (normalized)
    xc = x - x.mean(axis=1, keepdims=True)
    num1 = (xc[:, :-1] * xc[:, 1:]).sum(axis=1)
    den = (xc * xc).sum(axis=1) + 1e-6
    f[:, 6] = num1 / den
    # 7: autocorrelation lag 2
    num2 = (xc[:, :-2] * xc[:, 2:]).sum(axis=1)
    f[:, 7] = num2 / den
    return f


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64 and card["classes"] == 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    Z = extract_features(X)  # (n, 8)

    rng = np.random.default_rng(SEED)
    # Linear: W (8, 2), b (2,)
    W = (rng.uniform(-1, 1, (N_FEAT, N_CLASS)) * np.sqrt(6.0 / N_FEAT)).astype(np.float32)
    b = np.zeros(N_CLASS, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    for _ in range(min(MAX_EPOCHS, int(np.ceil(SAMPLES / n)))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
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

    # Export: magic, n_feat, n_class, W[8*2], b[2] all float32 little-endian
    out = struct.pack("<3i", MAGIC, N_FEAT, N_CLASS)
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* tsfeat infer: ./infer weights.bin in.rec N
 * 8 handcrafted features + linear classifier (2 classes). */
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
    if (nw < 12 || hd[0] != 0x54534631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_feat = hd[1], n_class = hd[2];
    if (n_feat != 8 || n_class != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12L + 4L * (8 * 2 + 2);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W = (const float *)(hd + 3);
    const float *b = W + 16;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[8], logits[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        /* Compute 8 features from 64 bytes */
        float sum = 0.0f, sum2 = 0.0f;
        for (int j = 0; j < 64; j++) {
            float v = (float)xi[j];
            sum += v; sum2 += v * v;
        }
        float mean = sum / 64.0f;
        feat[0] = mean;
        feat[1] = sum2 / 64.0f - mean * mean;  /* variance */
        /* first differences */
        float sum_ad1 = 0.0f, sum_d1 = 0.0f, sum_d1_2 = 0.0f, max_ad1 = 0.0f;
        float prev = (float)xi[0];
        for (int j = 1; j < 64; j++) {
            float cur = (float)xi[j];
            float d1 = cur - prev;
            float ad1 = fabsf(d1);
            sum_ad1 += ad1;
            sum_d1 += d1;
            sum_d1_2 += d1 * d1;
            if (ad1 > max_ad1) max_ad1 = ad1;
            prev = cur;
        }
        feat[2] = sum_ad1 / 63.0f;  /* mean |diff1| */
        float mean_d1 = sum_d1 / 63.0f;
        feat[3] = sum_d1_2 / 63.0f - mean_d1 * mean_d1;  /* var(diff1) */
        feat[4] = max_ad1;
        /* second differences */
        float sum_ad2 = 0.0f;
        float d1_prev = (float)xi[1] - (float)xi[0];
        for (int j = 2; j < 64; j++) {
            float d1_cur = (float)xi[j] - (float)xi[j - 1];
            float d2 = d1_cur - d1_prev;
            sum_ad2 += fabsf(d2);
            d1_prev = d1_cur;
        }
        feat[5] = sum_ad2 / 62.0f;  /* mean |diff2| */
        /* autocorrelations */
        float xc[64], xc_sum2 = 0.0f;
        for (int j = 0; j < 64; j++) {
            xc[j] = (float)xi[j] - mean;
            xc_sum2 += xc[j] * xc[j];
        }
        float num1 = 0.0f, num2 = 0.0f;
        for (int j = 0; j < 63; j++) num1 += xc[j] * xc[j + 1];
        for (int j = 0; j < 62; j++) num2 += xc[j] * xc[j + 2];
        float den = xc_sum2 + 1e-6f;
        feat[6] = num1 / den;
        feat[7] = num2 / den;
        /* Linear classification */
        for (int c = 0; c < 2; c++) {
            float acc = b[c];
            for (int f = 0; f < 8; f++) acc += feat[f] * W[f * 2 + c];
            logits[c] = acc;
        }
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```