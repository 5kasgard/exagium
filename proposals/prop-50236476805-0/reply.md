```hypothesis
Family: label-tsfeat (time-series feature extractor + logistic regression). The 64-sample windows are quantized sinusoids; anomalies are spikes, level shifts, or frequency changes. Raw-byte linear models cannot easily detect these temporal patterns. Eight hand-crafted features (mean, std, max|diff|, mean_diff, zero-crossing rate of diff, lag-1 autocorrelation, min, max) capture these anomalies in O(64) time. A logistic regression on these features should beat label-linear on dev accuracy at ~200 FLOPs/item. If dev accuracy does not exceed label-linear by ≥1%, the feature set is insufficient for this task.
```
```python
"""label-tsfeat: time-series feature extraction + logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only."""
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x5453464C  # "TSFL"
F = 8  # number of features

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X):  # X: (n, 64) uint8
    n, d = X.shape
    assert d == 64
    x = X.astype(np.float32)
    feats = np.zeros((n, F), dtype=np.float32)
    # 0: mean
    feats[:, 0] = x.mean(axis=1)
    # 1: std
    feats[:, 1] = x.std(axis=1)
    # 2: max |diff|
    diff = np.abs(x[:, 1:] - x[:, :-1])
    feats[:, 2] = diff.max(axis=1)
    # 3: mean diff (level shift)
    feats[:, 3] = (x[:, -1] - x[:, 0]) / 63.0
    # 4: zero-crossing rate of diff
    diff_signed = x[:, 1:] - x[:, :-1]  # (n, 63)
    zc = ((diff_signed[:, 1:] * diff_signed[:, :-1]) < 0).sum(axis=1)
    feats[:, 4] = zc / 62.0
    # 5: lag-1 autocorrelation
    xm = x - x.mean(axis=1, keepdims=True)
    num = (xm[:, 1:] * xm[:, :-1]).sum(axis=1)
    den = (xm * xm).sum(axis=1)
    feats[:, 5] = np.where(den > 0, num / den, 0.0)
    # 6: min
    feats[:, 6] = x.min(axis=1)
    # 7: max
    feats[:, 7] = x.max(axis=1)
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    Z = extract_features(X_raw)  # (n, F)
    n, f = Z.shape
    assert f == F

    # z-score features on training set
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (Z - mu) / sd

    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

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

    # pack weights: magic, F, C, mu[F], sd[F], W[F*C], b[C] (all float32 little-endian)
    out = struct.pack("<3I", MAGIC, F, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-tsfeat inference: ./infer weights.bin in.rec N
 * Computes 8 time-series features per 64-byte window, normalizes, applies logistic regression. */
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
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x5453464C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F != 8 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12 + 4L * (2 * F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mu = (const float *)(hd + 3);
    const float *sd = mu + F;
    const float *W = sd + F;
    const float *b = W + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[8], score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // compute features in two passes for numerical stability
        float sum = 0.0f, sum_sq = 0.0f;
        float min_v = 255.0f, max_v = 0.0f;
        for (int j = 0; j < 64; j++) {
            float v = xi[j];
            sum += v;
            sum_sq += v * v;
            if (v < min_v) min_v = v;
            if (v > max_v) max_v = v;
        }
        float mean = sum / 64.0f;
        float variance = sum_sq / 64.0f - mean * mean;
        float std = variance > 0 ? sqrtf(variance) : 0.0f;

        // max |diff|, mean_diff, zero-crossing rate, autocorr
        float max_abs_diff = 0.0f;
        float prev_diff = xi[1] - xi[0];
        float abs_diff = prev_diff >= 0 ? prev_diff : -prev_diff;
        if (abs_diff > max_abs_diff) max_abs_diff = abs_diff;
        int zc = 0;
        float ac_num = 0.0f;
        for (int j = 1; j < 63; j++) {
            float diff = xi[j + 1] - xi[j];
            abs_diff = diff >= 0 ? diff : -diff;
            if (abs_diff > max_abs_diff) max_abs_diff = abs_diff;
            if (diff * prev_diff < 0) zc++;
            ac_num += (xi[j] - mean) * (xi[j - 1] - mean);
            prev_diff = diff;
        }
        float mean_diff = (xi[63] - xi[0]) / 63.0f;
        float zc_rate = zc / 62.0f;
        float ac_den = variance * 64.0f;
        float autocorr = ac_den > 0 ? ac_num / ac_den : 0.0f;

        // pack features
        feat[0] = mean;
        feat[1] = std;
        feat[2] = max_abs_diff;
        feat[3] = mean_diff;
        feat[4] = zc_rate;
        feat[5] = autocorr;
        feat[6] = min_v;
        feat[7] = max_v;

        // normalize and classify
        for (int c = 0; c < C; c++) score[c] = b[c];
        for (int f = 0; f < F; f++) {
            float z = (feat[f] - mu[f]) / sd[f];
            for (int c = 0; c < C; c++) score[c] += z * W[(long)f * C + c];
        }
        unsigned char best = score[1] > score[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```