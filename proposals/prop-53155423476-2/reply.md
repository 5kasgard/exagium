```hypothesis
Family: label-ar2 (AR(2) prediction-error statistics + logistic regression).
Why: Normal windows are noisy sinusoids; an AR(2) predictor fits them well. Anomalies (spikes, level shifts, frequency changes) produce distinct prediction-error signatures (large max|res|, non-zero mean, elevated variance). A 5-statistic logistic regressor on residuals is tiny, fast, and captures temporal structure that per-byte linear models miss.
Failure signal: Dev accuracy ≤ label-linear (≈90%) or inference cost > 2× label-linear.
```
```python
"""label-ar2: AR(2) prediction-error statistics + logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys
import numpy as np

SEED = 1
N_FEAT = 5  # mean_res, std_res, max_abs_res, mean_abs_res, acf1_res

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def decode(bytes_arr):
    """uint8[64] -> float64[64] in original scale ~[-4,4]."""
    return (bytes_arr.astype(np.float64) / 255.0) * 8.0 - 4.0

def ar2_coeffs(normal_windows):
    """Yule-Walker on pooled normal windows. Returns (a1, a2)."""
    # concatenate all normal windows
    x = np.concatenate(normal_windows)
    n = len(x)
    # autocovariances at lags 0,1,2
    r0 = np.mean(x * x)
    r1 = np.mean(x[:-1] * x[1:])
    r2 = np.mean(x[:-2] * x[2:])
    # solve [r0 r1; r1 r0] [a1; a2] = [r1; r2]
    det = r0 * r0 - r1 * r1
    if det == 0:
        return 0.0, 0.0
    a1 = (r0 * r1 - r1 * r2) / det
    a2 = (r0 * r2 - r1 * r1) / det
    return float(a1), float(a2)

def compute_features(window, a1, a2):
    """window: float64[64] -> 5 features."""
    # one-step predictions
    pred = np.zeros_like(window)
    pred[0] = 0.0
    pred[1] = a1 * window[0]
    for t in range(2, len(window)):
        pred[t] = a1 * window[t-1] + a2 * window[t-2]
    res = window - pred
    # statistics
    mean_res = np.mean(res)
    std_res = np.std(res)
    max_abs_res = np.max(np.abs(res))
    mean_abs_res = np.mean(np.abs(res))
    # acf1 of residuals
    if len(res) > 1 and std_res > 0:
        acf1 = np.mean(res[:-1] * res[1:]) / (std_res * std_res)
    else:
        acf1 = 0.0
    return np.array([mean_res, std_res, max_abs_res, mean_abs_res, acf1], dtype=np.float64)

def main():
    card = json.load(open(sys.argv[1]))
    # load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X_bytes.shape
    assert d == 64

    # decode all windows
    X_float = np.array([decode(X_bytes[i]) for i in range(n)], dtype=np.float64)

    # estimate AR(2) on normal (label 0) windows only
    normal_mask = (y == 0)
    normal_windows = [X_float[i] for i in range(n) if normal_mask[i]]
    a1, a2 = ar2_coeffs(normal_windows)

    # compute features for all windows
    feats = np.array([compute_features(X_float[i], a1, a2) for i in range(n)], dtype=np.float64)  # (n, 5)

    # standardize features on training set
    feat_mean = feats.mean(axis=0)
    feat_std = feats.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    Z = (feats - feat_mean) / feat_std  # (n, 5)

    # logistic regression with Adam (same as label-linear but on 5 features)
    C = card["classes"]  # 2
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (N_FEAT, C)) * math.sqrt(6.0 / N_FEAT)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx].astype(np.float32), y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t = 1  # simple Adam without bias correction (fixed epochs, small)
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * m / (np.sqrt(v) + 1e-8)

    # pack weights: magic, a1, a2, feat_mean[5], feat_std[5], W[5,2], b[2]
    # all float32 little-endian
    magic = 0x41523231  # "AR21"
    out = struct.pack("<I", magic)
    out += struct.pack("<ff", a1, a2)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-ar2 inference: ./infer weights.bin in.rec N
 * AR(2) prediction-error features + logistic regression. */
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
    if (nw < 4) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x41523231) { fprintf(stderr, "bad weights magic\n"); return 3; }
    if (nw != 4 + 2*4 + 5*4 + 5*4 + 5*2*4 + 2*4) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *p = (const float *)(wb + 4);
    float a1 = p[0], a2 = p[1];
    const float *feat_mean = p + 2;
    const float *feat_std = p + 7;
    const float *W = p + 12;          // 5 x 2
    const float *b = p + 12 + 10;     // 2

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // decode to float
        float win[64];
        for (int j = 0; j < 64; j++) {
            win[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;
        }

        // AR(2) prediction errors
        float pred[64] = {0};
        pred[0] = 0.0f;
        pred[1] = a1 * win[0];
        for (int t = 2; t < 64; t++) {
            pred[t] = a1 * win[t-1] + a2 * win[t-2];
        }
        float res[64];
        for (int t = 0; t < 64; t++) res[t] = win[t] - pred[t];

        // features
        float mean_res = 0, std_res = 0, max_abs_res = 0, mean_abs_res = 0, acf1_res = 0;
        for (int t = 0; t < 64; t++) {
            mean_res += res[t];
            float ar = fabsf(res[t]);
            mean_abs_res += ar;
            if (ar > max_abs_res) max_abs_res = ar;
        }
        mean_res /= 64.0f;
        mean_abs_res /= 64.0f;
        for (int t = 0; t < 64; t++) {
            float d = res[t] - mean_res;
            std_res += d * d;
        }
        std_res = sqrtf(std_res / 64.0f);
        if (std_res > 0) {
            float num = 0;
            for (int t = 0; t < 63; t++) num += (res[t] - mean_res) * (res[t+1] - mean_res);
            acf1_res = num / (63.0f * std_res * std_res);
        }

        // standardize
        float feat[5] = {mean_res, std_res, max_abs_res, mean_abs_res, acf1_res};
        for (int f = 0; f < 5; f++) {
            feat[f] = (feat[f] - feat_mean[f]) / feat_std[f];
        }

        // logistic regression
        float scores[2] = {b[0], b[1]};
        for (int f = 0; f < 5; f++) {
            scores[0] += feat[f] * W[f*2 + 0];
            scores[1] += feat[f] * W[f*2 + 1];
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```