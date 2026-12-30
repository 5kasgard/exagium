```hypothesis
Family: label-sinfeat (sinusoid anomaly features + logistic regression). The task detects three anomaly types in noisy sinusoids: spikes, level shifts, and frequency changes. Hand-crafted features targeting these (mean for level shifts, first/second difference extremes for spikes, zero-crossing rate and lag-1 autocorrelation for frequency changes) are highly discriminative and cheap to compute. Logistic regression on 10 normalized features adds minimal inference cost. Failure: dev accuracy below 0.97 (featlog achieves 0.9795), meaning features don't capture the anomaly signatures.
```
```python
"""label-sinfeat: time-series features for sinusoid anomaly detection + logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin
Features (10): mean, std, max|diff1|, mean|diff1|, max|diff2|, zero_cross, autocorr1, peak_count, n_above_3sd, n_below_3sd.
Logistic regression (2 classes) with Adam, L2, deterministic seed."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x53494E46  # "SINF"
N_FEAT = 10


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    F = np.zeros((n, N_FEAT), dtype=np.float32)
    x = X.astype(np.float32)
    # mean, std
    mean = x.mean(axis=1)
    std = x.std(axis=1) + 1e-6
    F[:, 0] = mean
    F[:, 1] = std
    # diff1
    diff1 = x[:, 1:] - x[:, :-1]  # (n, 63)
    abs_diff1 = np.abs(diff1)
    F[:, 2] = abs_diff1.max(axis=1)
    F[:, 3] = abs_diff1.mean(axis=1)
    # diff2
    diff2 = x[:, 2:] - 2 * x[:, 1:-1] + x[:, :-2]  # (n, 62)
    F[:, 4] = np.abs(diff2).max(axis=1)
    # zero crossings of (x - mean)
    centered = x - mean[:, None]
    signs = np.sign(centered)
    zero_cross = ((signs[:, 1:] * signs[:, :-1]) < 0).sum(axis=1)
    F[:, 5] = zero_cross.astype(np.float32)
    # autocorr lag 1
    num = (centered[:, 1:] * centered[:, :-1]).sum(axis=1)
    den = (centered * centered).sum(axis=1) + 1e-6
    F[:, 6] = num / den
    # peak count (local maxima)
    peaks = ((x[:, 1:-1] > x[:, :-2]) & (x[:, 1:-1] > x[:, 2:])).sum(axis=1)
    F[:, 7] = peaks.astype(np.float32)
    # count above/below mean +- 3*std
    hi = mean + 3 * std
    lo = mean - 3 * std
    F[:, 8] = (x > hi[:, None]).sum(axis=1).astype(np.float32)
    F[:, 9] = (x < lo[:, None]).sum(axis=1).astype(np.float32)
    return F


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2
    rng = np.random.default_rng(SEED)

    F = extract_features(X)  # (n, 10)
    n, d = F.shape
    assert d == N_FEAT

    # normalize features using training statistics
    feat_mean = F.mean(axis=0).astype(np.float32)
    feat_std = F.std(axis=0).astype(np.float32) + 1e-6
    Z = (F - feat_mean) / feat_std  # (n, 10)

    # logistic regression weights: W (10, 2), b (2,)
    W = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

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

    # save weights
    # format: magic, F, C, feat_mean[F], feat_std[F], W[F*C], b[C] (all float32 LE)
    out = struct.pack("<3I", MAGIC, N_FEAT, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-sinfeat infer: ./infer weights.bin in.rec N
 * Input: 64-byte windows. Output: 1-byte class (0/1).
 * Weights: magic 0x53494E46, F=10, C=2, feat_mean[10], feat_std[10], W[10*2], b[2] (float32 LE). */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x53494E46) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F != 10 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t expected = 12 + 4UL * (F * 2 + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *feat_mean = (const float *)(hd + 3);
    const float *feat_std  = feat_mean + F;
    const float *W = feat_std + F;
    const float *b = W + (size_t)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[10], scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Feature 0: mean, Feature 1: std
        float sum = 0.0f, sum2 = 0.0f;
        for (int j = 0; j < 64; j++) {
            float v = xi[j];
            sum += v;
            sum2 += v * v;
        }
        float mean = sum / 64.0f;
        float variance = sum2 / 64.0f - mean * mean;
        float std = sqrtf(variance > 0 ? variance : 1e-6f);

        feat[0] = mean;
        feat[1] = std;

        // diff1 stats
        float max_abs_diff1 = 0.0f, sum_abs_diff1 = 0.0f;
        float prev = xi[0];
        for (int j = 1; j < 64; j++) {
            float cur = xi[j];
            float d = fabsf(cur - prev);
            if (d > max_abs_diff1) max_abs_diff1 = d;
            sum_abs_diff1 += d;
            prev = cur;
        }
        feat[2] = max_abs_diff1;
        feat[3] = sum_abs_diff1 / 63.0f;

        // diff2 max abs
        float max_abs_diff2 = 0.0f;
        float prev2 = xi[0], prev1 = xi[1];
        for (int j = 2; j < 64; j++) {
            float cur = xi[j];
            float d = fabsf(cur - 2.0f * prev1 + prev2);
            if (d > max_abs_diff2) max_abs_diff2 = d;
            prev2 = prev1;
            prev1 = cur;
        }
        feat[4] = max_abs_diff2;

        // zero crossings of centered signal
        int zero_cross = 0;
        float centered_prev = xi[0] - mean;
        for (int j = 1; j < 64; j++) {
            float centered_cur = xi[j] - mean;
            if ((centered_prev >= 0 && centered_cur < 0) || (centered_prev < 0 && centered_cur >= 0))
                zero_cross++;
            centered_prev = centered_cur;
        }
        feat[5] = (float)zero_cross;

        // autocorr lag 1
        float num = 0.0f, den = 0.0f;
        centered_prev = xi[0] - mean;
        for (int j = 1; j < 64; j++) {
            float centered_cur = xi[j] - mean;
            num += centered_prev * centered_cur;
            den += centered_prev * centered_prev;
            centered_prev = centered_cur;
        }
        den += centered_prev * centered_prev; // last sample
        feat[6] = num / (den + 1e-6f);

        // peak count (local maxima)
        int peaks = 0;
        for (int j = 1; j < 63; j++) {
            if (xi[j] > xi[j-1] && xi[j] > xi[j+1]) peaks++;
        }
        feat[7] = (float)peaks;

        // count above mean+3std, below mean-3std
        float hi = mean + 3.0f * std;
        float lo = mean - 3.0f * std;
        int n_hi = 0, n_lo = 0;
        for (int j = 0; j < 64; j++) {
            float v = xi[j];
            if (v > hi) n_hi++;
            if (v < lo) n_lo++;
        }
        feat[8] = (float)n_hi;
        feat[9] = (float)n_lo;

        // normalize
        for (int f = 0; f < F; f++)
            feat[f] = (feat[f] - feat_mean[f]) / feat_std[f];

        // linear scores
        scores[0] = b[0];
        scores[1] = b[1];
        for (int f = 0; f < F; f++) {
            scores[0] += feat[f] * W[f * 2 + 0];
            scores[1] += feat[f] * W[f * 2 + 1];
        }

        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```