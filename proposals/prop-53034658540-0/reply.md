```hypothesis
Family: label-statmlp. Anomalies (spike, level shift, frequency change) create distinct statistical signatures in a 64-sample window. A tiny MLP (10 features → 16 ReLU → 2 logits) on handcrafted statistics (mean, std, min, max, range, zero-crossing rate, half-window mean diff, max adjacent diff, lag-1 autocorr, second-difference energy) captures non-linear interactions that per-sample linear models miss. With ~2k FLOPs/item it should beat label-linear on dev accuracy; if dev accuracy ≤ label-linear + 0.5%, the family does not justify its complexity.
```
```python
"""label-statmlp: statistical features + 1-hidden-layer MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x53544D4C, nfeat, H, C; float32 feat_mean[nfeat], feat_std[nfeat];
W1[H][nfeat], b1[H], W2[C][H], b2[C] (all row-major)."""
import json, math, struct, sys

import numpy as np

H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
NFEAT = 10


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, NFEAT), dtype=np.float32)
    x = X.astype(np.float32)
    # 0: mean
    f[:, 0] = x.mean(axis=1)
    # 1: std
    f[:, 1] = x.std(axis=1)
    # 2: min
    f[:, 2] = x.min(axis=1)
    # 3: max
    f[:, 3] = x.max(axis=1)
    # 4: range
    f[:, 4] = f[:, 3] - f[:, 2]
    # 5: zero-crossing rate (after subtracting mean)
    xc = x - f[:, 0:1]
    signs = np.sign(xc)
    zc = ((signs[:, :-1] * signs[:, 1:]) < 0).sum(axis=1).astype(np.float32)
    f[:, 5] = zc / 63.0
    # 6: half-window mean diff (first 32 vs last 32)
    f[:, 6] = x[:, :32].mean(axis=1) - x[:, 32:].mean(axis=1)
    # 7: max adjacent absolute difference
    diff = np.abs(x[:, 1:] - x[:, :-1])
    f[:, 7] = diff.max(axis=1)
    # 8: lag-1 autocorrelation
    xm = x - f[:, 0:1]
    num = (xm[:, :-1] * xm[:, 1:]).sum(axis=1)
    den = (xm * xm).sum(axis=1) + 1e-8
    f[:, 8] = num / den
    # 9: second-difference energy (sum of squared second differences)
    d2 = x[:, 2:] - 2 * x[:, 1:-1] + x[:, :-2]
    f[:, 9] = (d2 * d2).sum(axis=1)
    return f


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]

    feat = compute_features(X_bytes)
    # normalize features
    feat_mean = feat.mean(axis=0)
    feat_std = feat.std(axis=0) + 1e-8
    Z = ((feat - feat_mean) / feat_std).astype(np.float32)

    n, k = Z.shape
    assert k == NFEAT

    rng = np.random.default_rng(SEED)
    # He init for ReLU
    W1 = (rng.normal(0, math.sqrt(2.0 / k), (H, k))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / H), (C, H))).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # forward
            a1 = z @ W1.T + b1
            h = np.maximum(a1, 0)
            logits = h @ W2.T + b2
            g = softmax_grad(logits, yy)
            # backward
            grad_W2 = g.T @ h + L2 * W2
            grad_b2 = g.sum(axis=0)
            gh = g @ W2
            gh *= (a1 > 0)
            grad_W1 = gh.T @ z + L2 * W1
            grad_b1 = gh.sum(axis=0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    # magic, nfeat, H, C
    out = struct.pack("<4i", 0x53544D4C, NFEAT, H, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-statmlp infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights format: magic 0x53544D4C, nfeat, H, C; float32 feat_mean[nfeat], feat_std[nfeat];
 * W1[H][nfeat], b1[H], W2[C][H], b2[C] (row-major). */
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

/* insertion sort for 64 uint8 */
static void sort_u8(unsigned char *a, int n) {
    for (int i = 1; i < n; i++) {
        unsigned char key = a[i];
        int j = i - 1;
        while (j >= 0 && a[j] > key) { a[j + 1] = a[j]; j--; }
        a[j + 1] = key;
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x53544D4C) { fprintf(stderr, "bad weights\n"); return 3; }
    int nfeat = hd[1], H = hd[2], C = hd[3];
    if (nfeat != 10 || C != 2 || H != 16) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 16L + 4L * (2 * nfeat + H * nfeat + H + C * H + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *feat_mean = (const float *)(hd + 4);
    const float *feat_std = feat_mean + nfeat;
    const float *W1 = feat_std + nfeat;
    const float *b1 = W1 + H * nfeat;
    const float *W2 = b1 + H;
    const float *b2 = W2 + C * H;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    unsigned char window[64];
    float feat[10];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        memcpy(window, xi, 64);

        // compute features
        float sum = 0.0f, sum2 = 0.0f;
        unsigned char minv = 255, maxv = 0;
        for (int j = 0; j < 64; j++) {
            float v = window[j];
            sum += v;
            sum2 += v * v;
            if (v < minv) minv = v;
            if (v > maxv) maxv = v;
        }
        float mean = sum / 64.0f;
        float std = sqrtf(sum2 / 64.0f - mean * mean);
        if (std < 1e-8f) std = 1e-8f;
        feat[0] = mean;
        feat[1] = std;
        feat[2] = minv;
        feat[3] = maxv;
        feat[4] = maxv - minv;

        // zero-crossing rate
        int zc = 0;
        float prev = window[0] - mean;
        for (int j = 1; j < 64; j++) {
            float cur = window[j] - mean;
            if (prev * cur < 0) zc++;
            prev = cur;
        }
        feat[5] = zc / 63.0f;

        // half-window mean diff
        float sum_first = 0, sum_second = 0;
        for (int j = 0; j < 32; j++) sum_first += window[j];
        for (int j = 32; j < 64; j++) sum_second += window[j];
        feat[6] = sum_first / 32.0f - sum_second / 32.0f;

        // max adjacent absolute difference
        float max_adj = 0;
        for (int j = 1; j < 64; j++) {
            float d = fabsf(window[j] - window[j-1]);
            if (d > max_adj) max_adj = d;
        }
        feat[7] = max_adj;

        // lag-1 autocorrelation
        float num = 0, den = 0;
        for (int j = 1; j < 64; j++) {
            float x1 = window[j-1] - mean;
            float x2 = window[j] - mean;
            num += x1 * x2;
            den += x1 * x1;
        }
        den += (window[63] - mean) * (window[63] - mean); // add last for denominator (sum of squares)
        feat[8] = num / (den + 1e-8f);

        // second-difference energy
        float d2e = 0;
        for (int j = 2; j < 64; j++) {
            float d2 = window[j] - 2*window[j-1] + window[j-2];
            d2e += d2 * d2;
        }
        feat[9] = d2e;

        // normalize features
        for (int j = 0; j < nfeat; j++) {
            feat[j] = (feat[j] - feat_mean[j]) / feat_std[j];
        }

        // forward: h = ReLU(W1 * feat + b1)
        for (int u = 0; u < H; u++) {
            float acc = b1[u];
            for (int j = 0; j < nfeat; j++) acc += feat[j] * W1[u * nfeat + j];
            h[u] = acc > 0 ? acc : 0;
        }
        // logits = W2 * h + b2
        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            for (int u = 0; u < H; u++) acc += h[u] * W2[c * H + u];
            logits[c] = acc;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```