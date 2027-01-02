```hypothesis
Family: anomgoertzel. Uses a Goertzel algorithm to measure energy at the dominant sinusoid frequency and its neighbors, plus time-domain features (mean, std, max diff, spike count). A logistic regression on these 10 features should capture the three anomaly types (spike, level shift, frequency change) with very low inference cost. If it fails to beat label-linear, the anomalies likely require more complex spectral/temporal patterns than these hand-crafted features provide.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
VAL_FRACTION = 0.2
LR_GRID = [0.01, 0.1, 0.5]
EPOCHS_GRID = [50, 100, 200]
L2 = 1e-4
BATCH = 64
MAGIC = 0x414E4F4D  # "ANOM"
VERSION = 1
N_FEATURES = 10

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def dequantize(bytes_arr):
    # (x+4)/8*255 rounded -> x = byte/255*8 - 4
    return (bytes_arr.astype(np.float32) / 255.0) * 8.0 - 4.0

def goertzel_mag(x, k):
    N = len(x)
    omega = 2.0 * math.pi * k / N
    coeff = 2.0 * math.cos(omega)
    s0 = s1 = s2 = 0.0
    for val in x:
        s0 = val + coeff * s1 - s2
        s2 = s1
        s1 = s0
    real = s1 - s2 * math.cos(omega)
    imag = s2 * math.sin(omega)
    return math.sqrt(real*real + imag*imag)

def compute_features(x, k0):
    # x: float32 array of length 64
    feats = np.zeros(N_FEATURES, dtype=np.float32)
    feats[0] = x.mean()
    feats[1] = x.std()
    feats[2] = np.abs(x).max()
    diff1 = np.diff(x)
    feats[3] = np.abs(diff1).max()
    diff2 = np.diff(diff1)
    feats[4] = np.abs(diff2).max()
    feats[5] = (x*x).sum()
    feats[6] = goertzel_mag(x, k0)
    feats[7] = goertzel_mag(x, max(1, k0-1))
    feats[8] = goertzel_mag(x, min(31, k0+1))
    feats[9] = np.sum(x > feats[0] + 4.0 * feats[1])
    return feats

def logistic_regression_train(X, y, lr, epochs, l2, rng):
    n, d = X.shape
    w = rng.normal(0, 0.01, d).astype(np.float32)
    b = np.float32(0.0)
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_b, v_b = np.float32(0.0), np.float32(0.0)
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            logits = xb @ w + b
            probs = 1.0 / (1.0 + np.exp(-logits))
            grad = probs - yb
            gw = (xb.T @ grad) / len(yb) + l2 * w
            gb = grad.mean()
            t += 1
            m_w = 0.9 * m_w + 0.1 * gw
            v_w = 0.999 * v_w + 0.001 * gw * gw
            m_b = 0.9 * m_b + 0.1 * gb
            v_b = 0.999 * v_b + 0.001 * gb * gb
            w -= lr * (m_w / (1 - 0.9**t)) / (np.sqrt(v_w / (1 - 0.999**t)) + 1e-8)
            b -= lr * (m_b / (1 - 0.9**t)) / (np.sqrt(v_b / (1 - 0.999**t)) + 1e-8)
    return w, b

def accuracy(X, y, w, b):
    logits = X @ w + b
    preds = (logits > 0).astype(np.int64)
    return (preds == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n_total = X_bytes.shape[0]
    n_val = int(n_total * VAL_FRACTION)
    n_train = n_total - n_val

    rng = np.random.default_rng(SEED)

    # Dequantize all
    X_float = np.array([dequantize(X_bytes[i]) for i in range(n_total)])

    # Find dominant frequency k0 using normal windows in training portion
    train_mask = y[:n_train] == 0
    if train_mask.sum() == 0:
        train_mask = np.ones(n_train, dtype=bool)
    normal_spec = np.zeros(33, dtype=np.float64)
    for i in range(n_train):
        if train_mask[i]:
            spec = np.abs(np.fft.rfft(X_float[i]))
            normal_spec += spec
    normal_spec /= train_mask.sum()
    k0 = int(np.argmax(normal_spec[1:])) + 1  # exclude DC
    if k0 == 0: k0 = 1
    if k0 > 31: k0 = 31

    # Compute features for all samples
    feats = np.array([compute_features(X_float[i], k0) for i in range(n_total)], dtype=np.float32)

    # Standardize using training portion
    mean = feats[:n_train].mean(axis=0)
    std = feats[:n_train].std(axis=0)
    std[std == 0] = 1.0
    feats_std = (feats - mean) / std

    # Split
    X_tr, y_tr = feats_std[:n_train], y[:n_train]
    X_val, y_val = feats_std[n_train:], y[n_train:]

    # Grid search
    best_acc, best_w, best_b, best_lr, best_epochs = -1, None, None, None, None
    for lr in LR_GRID:
        for epochs in EPOCHS_GRID:
            w, b = logistic_regression_train(X_tr, y_tr, lr, epochs, L2, rng)
            acc = accuracy(X_val, y_val, w, b)
            if acc > best_acc:
                best_acc, best_w, best_b, best_lr, best_epochs = acc, w, b, lr, epochs

    # Retrain on all data with best hyperparameters
    X_all, y_all = feats_std, y
    w, b = logistic_regression_train(X_all, y_all, best_lr, best_epochs, L2, rng)

    # Write weights
    out = struct.pack("<4I", MAGIC, VERSION, k0, N_FEATURES)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define MAGIC 0x414E4F4D
#define VERSION 1
#define N_FEATURES 10
#define WINDOW_LEN 64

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

static float goertzel_mag(const float *x, int k) {
    float omega = 2.0f * M_PI * k / WINDOW_LEN;
    float coeff = 2.0f * cosf(omega);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
    for (int i = 0; i < WINDOW_LEN; i++) {
        s0 = x[i] + coeff * s1 - s2;
        s2 = s1;
        s1 = s0;
    }
    float real = s1 - s2 * cosf(omega);
    float imag = s2 * sinf(omega);
    return sqrtf(real*real + imag*imag);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != MAGIC || hd[1] != VERSION) { fprintf(stderr, "bad weights magic/version\n"); return 3; }
    uint32_t k0 = hd[2];
    uint32_t nf = hd[3];
    if (nf != N_FEATURES) { fprintf(stderr, "bad feature count\n"); return 3; }
    float *floats = (float *)(hd + 4);
    float *mean = floats;
    float *std = floats + N_FEATURES;
    float *w = floats + 2 * N_FEATURES;
    float b = floats[3 * N_FEATURES];
    long expected = 16 + 4L * (3 * N_FEATURES + 1);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float window[WINDOW_LEN];
    float feats[N_FEATURES];
    float feats_std[N_FEATURES];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != WINDOW_LEN) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, WINDOW_LEN); return 3; }
        for (int j = 0; j < WINDOW_LEN; j++) {
            window[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;
        }
        // features
        float sum = 0.0f, sum2 = 0.0f;
        float max_abs = 0.0f;
        for (int j = 0; j < WINDOW_LEN; j++) {
            float v = window[j];
            sum += v;
            sum2 += v*v;
            float av = v >= 0 ? v : -v;
            if (av > max_abs) max_abs = av;
        }
        feats[0] = sum / WINDOW_LEN;
        feats[1] = sqrtf(sum2 / WINDOW_LEN - feats[0]*feats[0]);
        feats[2] = max_abs;
        float max_diff1 = 0.0f, max_diff2 = 0.0f;
        float prev = window[0];
        float prev_diff = 0.0f;
        for (int j = 1; j < WINDOW_LEN; j++) {
            float diff = window[j] - prev;
            float ad = diff >= 0 ? diff : -diff;
            if (ad > max_diff1) max_diff1 = ad;
            float diff2 = diff - prev_diff;
            float ad2 = diff2 >= 0 ? diff2 : -diff2;
            if (ad2 > max_diff2) max_diff2 = ad2;
            prev = window[j];
            prev_diff = diff;
        }
        feats[3] = max_diff1;
        feats[4] = max_diff2;
        feats[5] = sum2;
        feats[6] = goertzel_mag(window, k0);
        feats[7] = goertzel_mag(window, k0 > 1 ? k0 - 1 : 1);
        feats[8] = goertzel_mag(window, k0 < 31 ? k0 + 1 : 31);
        int spike_cnt = 0;
        float thresh = feats[0] + 4.0f * feats[1];
        for (int j = 0; j < WINDOW_LEN; j++) if (window[j] > thresh) spike_cnt++;
        feats[9] = (float)spike_cnt;

        // standardize
        for (int j = 0; j < N_FEATURES; j++) feats_std[j] = (feats[j] - mean[j]) / std[j];

        // logistic regression
        float logit = b;
        for (int j = 0; j < N_FEATURES; j++) logit += feats_std[j] * w[j];
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```