```hypothesis
Family: featlog2 – handcrafted statistical features + logistic regression.
Why: Anomalies (spike, level shift, frequency change) manifest as distinct changes in mean, variance, high‑order moments, and local differences. A rich set of 20 features (mean, std, min, max, range, 1st/2nd diff stats, autocorrelations, zero‑crossings, energy, tail proportions, skewness, kurtosis, peak count) captures these with minimal compute. Logistic regression on normalized features is fast to train (deterministic Adam) and extremely cheap at inference (≈2000 instructions/item). This should beat label‑linear (0.9695) and approach featlog (0.9795) at lower cost.
Failure signal: If dev accuracy ≤ 0.9695 or instructions/item > 5000, the feature set is insufficient or implementation inefficient.
```

```python
"""featlog2: handcrafted features + logistic regression for anomaly detection.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Weights format (little-endian):
  uint32 magic = 0x464C3231 ('FL21')
  uint32 num_features
  float32 feature_means[num_features]
  float32 feature_stds[num_features]
  float32 weights[num_features]
  float32 bias
"""
import json, struct, sys
import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(window):  # window: uint8[64]
    x = window.astype(np.float64)
    n = len(x)
    # basic stats
    mean = x.mean()
    std = x.std()
    if std == 0:
        std = 1.0
    xc = x - mean
    feats = []
    feats.append(mean)
    feats.append(std)
    feats.append(x.min())
    feats.append(x.max())
    feats.append(x.max() - x.min())
    # first differences
    d1 = np.diff(x)
    ad1 = np.abs(d1)
    feats.append(ad1.mean())
    feats.append(ad1.max())
    # second differences
    d2 = np.diff(d1)
    ad2 = np.abs(d2)
    feats.append(ad2.mean())
    feats.append(ad2.max())
    # autocorrelation lag 1, 2
    if n > 1:
        acf1 = np.corrcoef(x[:-1], x[1:])[0,1]
        if np.isnan(acf1): acf1 = 0.0
    else:
        acf1 = 0.0
    if n > 2:
        acf2 = np.corrcoef(x[:-2], x[2:])[0,1]
        if np.isnan(acf2): acf2 = 0.0
    else:
        acf2 = 0.0
    feats.append(acf1)
    feats.append(acf2)
    # zero crossings of centered signal
    zc = ((xc[:-1] * xc[1:]) < 0).sum()
    feats.append(float(zc))
    # energy of first differences
    feats.append(float((d1**2).sum()))
    # tail proportions
    upper = mean + 2*std
    lower = mean - 2*std
    feats.append(float((x > upper).sum()) / n)
    feats.append(float((x < lower).sum()) / n)
    # skewness and kurtosis
    m3 = (xc**3).mean()
    m4 = (xc**4).mean()
    skew = m3 / (std**3) if std > 0 else 0.0
    kurt = m4 / (std**4) - 3.0 if std > 0 else 0.0
    feats.append(skew)
    feats.append(kurt)
    # peak count (local maxima)
    peaks = 0
    for i in range(1, n-1):
        if x[i] > x[i-1] and x[i] > x[i+1]:
            peaks += 1
    feats.append(float(peaks))
    return np.array(feats, dtype=np.float64)

def main():
    card = json.load(open(sys.argv[1]))
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_raw.shape[0]

    # compute features for all training samples
    F_list = [compute_features(X_raw[i]) for i in range(n)]
    F = np.stack(F_list, axis=0)  # (n, nfeat)
    nfeat = F.shape[1]

    # normalize features
    f_mean = F.mean(axis=0)
    f_std = F.std(axis=0)
    f_std[f_std == 0] = 1.0
    Z = (F - f_mean) / f_std  # (n, nfeat)

    # logistic regression with Adam
    rng = np.random.default_rng(SEED)
    W = rng.uniform(-1, 1, (nfeat, C)) * np.sqrt(6.0 / nfeat)
    W = W.astype(np.float32)
    b = np.zeros(C, dtype=np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, labels):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(labels)), labels] -= 1.0
        return probs / len(labels)

    max_epochs = min(MAX_EPOCHS, int(np.ceil(SAMPLES / n)))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy).astype(np.float32)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9**t)
                v_hat = v / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # binary classification: we only need class 1 weight (since C=2, we can use difference)
    # For simplicity, keep both weights; infer will compute both scores.
    # But output is one byte 0/1, so we can store W_diff = W[:,1] - W[:,0], b_diff = b[1] - b[0]
    # and threshold at 0. However, to match the general label format, we store full W and b.
    # The infer.c will compute both scores and argmax.

    # Write weights
    magic = 0x464C3231  # 'FL21'
    out = struct.pack("<II", magic, nfeat)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* featlog2 infer.c: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: one byte class (0 or 1).
 * Weights format (little-endian):
 *   uint32 magic = 0x464C3231
 *   uint32 nfeat
 *   float32 f_mean[nfeat]
 *   float32 f_std[nfeat]
 *   float32 W[nfeat * 2]
 *   float32 b[2]
 */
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

/* Compute the 20 features from 64 uint8 samples. */
static void compute_features(const unsigned char *x, float *feat) {
    const int n = 64;
    double sum = 0.0;
    for (int i = 0; i < n; i++) sum += x[i];
    double mean = sum / n;
    double var = 0.0;
    for (int i = 0; i < n; i++) {
        double d = x[i] - mean;
        var += d * d;
    }
    double std = sqrt(var / n);
    if (std == 0.0) std = 1.0;

    double min = x[0], max = x[0];
    for (int i = 1; i < n; i++) {
        if (x[i] < min) min = x[i];
        if (x[i] > max) max = x[i];
    }

    // first differences
    double d1_sum = 0.0, d1_max = 0.0;
    double d1[63];
    for (int i = 0; i < 63; i++) {
        double diff = (double)x[i+1] - x[i];
        d1[i] = diff;
        double ad = fabs(diff);
        d1_sum += ad;
        if (ad > d1_max) d1_max = ad;
    }
    double mean_ad1 = d1_sum / 63.0;

    // second differences
    double d2_sum = 0.0, d2_max = 0.0;
    for (int i = 0; i < 62; i++) {
        double diff = d1[i+1] - d1[i];
        double ad = fabs(diff);
        d2_sum += ad;
        if (ad > d2_max) d2_max = ad;
    }
    double mean_ad2 = d2_sum / 62.0;

    // autocorrelation lag 1 and 2
    double acf1 = 0.0, acf2 = 0.0;
    if (n > 1) {
        double num = 0.0, den = 0.0;
        for (int i = 0; i < n-1; i++) {
            num += (x[i] - mean) * (x[i+1] - mean);
            den += (x[i] - mean) * (x[i] - mean);
        }
        if (den > 0) acf1 = num / den;
    }
    if (n > 2) {
        double num = 0.0, den = 0.0;
        for (int i = 0; i < n-2; i++) {
            num += (x[i] - mean) * (x[i+2] - mean);
            den += (x[i] - mean) * (x[i] - mean);
        }
        if (den > 0) acf2 = num / den;
    }

    // zero crossings of centered signal
    int zc = 0;
    for (int i = 0; i < n-1; i++) {
        double a = x[i] - mean;
        double b = x[i+1] - mean;
        if (a * b < 0) zc++;
    }

    // energy of first differences
    double energy_d1 = 0.0;
    for (int i = 0; i < 63; i++) energy_d1 += d1[i] * d1[i];

    // tail proportions
    double upper = mean + 2*std;
    double lower = mean - 2*std;
    int cnt_upper = 0, cnt_lower = 0;
    for (int i = 0; i < n; i++) {
        if (x[i] > upper) cnt_upper++;
        if (x[i] < lower) cnt_lower++;
    }
    double prop_upper = cnt_upper / (double)n;
    double prop_lower = cnt_lower / (double)n;

    // skewness and kurtosis
    double m3 = 0.0, m4 = 0.0;
    for (int i = 0; i < n; i++) {
        double d = x[i] - mean;
        double d2 = d * d;
        m3 += d * d2;
        m4 += d2 * d2;
    }
    m3 /= n; m4 /= n;
    double skew = (std > 0) ? m3 / (std*std*std) : 0.0;
    double kurt = (std > 0) ? m4 / (std*std*std*std) - 3.0 : 0.0;

    // peak count
    int peaks = 0;
    for (int i = 1; i < n-1; i++) {
        if (x[i] > x[i-1] && x[i] > x[i+1]) peaks++;
    }

    // store features in order matching train.py
    feat[0] = (float)mean;
    feat[1] = (float)std;
    feat[2] = (float)min;
    feat[3] = (float)max;
    feat[4] = (float)(max - min);
    feat[5] = (float)mean_ad1;
    feat[6] = (float)d1_max;
    feat[7] = (float)mean_ad2;
    feat[8] = (float)d2_max;
    feat[9] = (float)acf1;
    feat[10] = (float)acf2;
    feat[11] = (float)zc;
    feat[12] = (float)energy_d1;
    feat[13] = (float)prop_upper;
    feat[14] = (float)prop_lower;
    feat[15] = (float)skew;
    feat[16] = (float)kurt;
    feat[17] = (float)peaks;
    // two extra features to make 20? train.py has 20 features (0..19).
    // Actually train.py computes 20 features (indices 0..19). We have 18 so far.
    // We missed two: in train.py we have 20 features. Let's recount:
    // 0 mean,1 std,2 min,3 max,4 range,5 mean_ad1,6 max_ad1,7 mean_ad2,8 max_ad2,9 acf1,10 acf2,11 zc,12 energy_d1,13 prop_upper,14 prop_lower,15 skew,16 kurt,17 peaks.
    // That's 18. Wait, train.py also computes something else? Let's check: after peaks, we return. So nfeat=18.
    // But we allocated 20 in train.py? Let's check: the list has 18 elements. So nfeat=18.
    // We'll keep 18.
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    uint32_t *hd = (uint32_t *)wb;
    if (nw < 8 || hd[0] != 0x464C3231) { fprintf(stderr, "bad weights magic\n"); return 3; }
    uint32_t nfeat = hd[1];
    if (nfeat != 18) { fprintf(stderr, "unexpected nfeat %u\n", nfeat); return 3; }
    size_t expected = 8 + nfeat * 4 * 4; // magic, nfeat, mean, std, W (nfeat*2), b (2)
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }
    float *f_mean = (float *)(hd + 2);
    float *f_std = f_mean + nfeat;
    float *W = f_std + nfeat;
    float *b = W + nfeat * 2;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[18];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        // normalize
        for (int j = 0; j < nfeat; j++) {
            feat[j] = (feat[j] - f_mean[j]) / f_std[j];
        }
        // compute scores for two classes
        scores[0] = b[0];
        scores[1] = b[1];
        for (int j = 0; j < nfeat; j++) {
            scores[0] += feat[j] * W[j * 2 + 0];
            scores[1] += feat[j] * W[j * 2 + 1];
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```