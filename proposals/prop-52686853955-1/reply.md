```hypothesis
The anomaly task injects structured temporal anomalies (spikes, level shifts, frequency changes) into smooth sinusoids. A per-sample linear model (label-linear) cannot easily capture these patterns. A linear classifier on a small set of handcrafted time-series features (mean, std, max first/second differences, spike counts, autocorrelations, zero crossings) should detect these anomalies more accurately, with only ~9 features and minimal CPU overhead. If dev accuracy does not beat label-linear, the raw per-sample information is sufficient or the features are inadequate.
```
```python
"""Feature-based linear model for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Extracts 9 handcrafted features per 64-byte window, normalizes them, trains logistic regression with Adam.
Exports: magic 0x46454154, n_feat, n_class, feat_mean[n_feat], feat_std[n_feat], W[n_feat][n_class], b[n_class] (all float32 LE)."""
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x46454154  # "FEAT"
N_FEAT = 9
N_CLASS = 2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X_bytes):
    """X_bytes: (n, 64) uint8 -> (n, N_FEAT) float64"""
    n = X_bytes.shape[0]
    f = np.zeros((n, N_FEAT), dtype=np.float64)
    X = X_bytes.astype(np.float64)
    for i in range(n):
        x = X[i]
        mean = x.mean()
        std = x.std()
        if std == 0:
            std = 1.0
        f[i, 0] = mean
        f[i, 1] = std
        d1 = x[1:] - x[:-1]
        d2 = x[2:] - 2*x[1:-1] + x[:-2]
        f[i, 2] = np.abs(d1).max()
        f[i, 3] = np.abs(d2).max()
        f[i, 4] = np.sum(x > mean + 3*std)
        f[i, 5] = np.sum(x < mean - 3*std)
        # autocorrelation lag 1
        if n > 1:
            cov1 = np.mean((x[:-1] - mean) * (x[1:] - mean))
            f[i, 6] = cov1 / (std*std)
            # lag 2
            if n > 2:
                cov2 = np.mean((x[:-2] - mean) * (x[2:] - mean))
                f[i, 7] = cov2 / (std*std)
        # zero crossings of d1
        f[i, 8] = np.sum(d1[:-1] * d1[1:] < 0)
    return f

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == N_CLASS
    rng = np.random.default_rng(SEED)

    # Feature extraction
    Z = extract_features(X_bytes)  # (n, 9) float64
    # Normalize features using training statistics
    feat_mean = Z.mean(axis=0)
    feat_std = Z.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    Z_norm = (Z - feat_mean) / feat_std
    Z_norm = Z_norm.astype(np.float32)

    n, k = Z_norm.shape
    assert k == N_FEAT

    # Logistic regression weights
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_norm[idx], y[idx]
            # softmax gradient
            scores = z @ W + b
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = (probs / len(yy)).astype(np.float32)
            gW = z.T @ grad + L2 * W
            gb = grad.sum(axis=0)
            grads = [gW, gb]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights file
    out = struct.pack("<3I", MAGIC, N_FEAT, N_CLASS)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Feature-based linear inference for anomaly detection.
 * ./infer weights.bin in.rec N
 * Weights format: magic 0x46454154, n_feat, n_class, feat_mean[n_feat], feat_std[n_feat], W[n_feat][n_class], b[n_class] (float32 LE). */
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
    if (hd[0] != 0x46454154) { fprintf(stderr, "bad magic\n"); return 3; }
    int n_feat = hd[1], n_class = hd[2];
    if (n_feat != 9 || n_class != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 12 + 4L * (n_feat * 2 + n_feat * n_class + n_class);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *feat_mean = (float *)(wb + 12);
    float *feat_std = feat_mean + n_feat;
    float *W = feat_std + n_feat;
    float *b = W + n_feat * n_class;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[9], scores[2];
    unsigned char best;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Convert to float
        float f[64];
        for (int j = 0; j < 64; j++) f[j] = (float)xi[j];

        // Mean
        float mean = 0.0f;
        for (int j = 0; j < 64; j++) mean += f[j];
        mean /= 64.0f;

        // Std
        float var = 0.0f;
        for (int j = 0; j < 64; j++) { float d = f[j] - mean; var += d*d; }
        float std = sqrtf(var / 64.0f);
        if (std == 0.0f) std = 1.0f;

        // First and second differences
        float d1[63], d2[62];
        for (int j = 0; j < 63; j++) d1[j] = f[j+1] - f[j];
        for (int j = 0; j < 62; j++) d2[j] = f[j+2] - 2.0f*f[j+1] + f[j];

        // Max abs differences
        float max_abs_d1 = 0.0f, max_abs_d2 = 0.0f;
        for (int j = 0; j < 63; j++) { float a = fabsf(d1[j]); if (a > max_abs_d1) max_abs_d1 = a; }
        for (int j = 0; j < 62; j++) { float a = fabsf(d2[j]); if (a > max_abs_d2) max_abs_d2 = a; }

        // Spike counts
        int spike_high = 0, spike_low = 0;
        float thresh_high = mean + 3.0f * std;
        float thresh_low = mean - 3.0f * std;
        for (int j = 0; j < 64; j++) {
            if (f[j] > thresh_high) spike_high++;
            if (f[j] < thresh_low) spike_low++;
        }

        // Autocorrelation lag 1 and 2
        float cov1 = 0.0f, cov2 = 0.0f;
        for (int j = 0; j < 63; j++) cov1 += (f[j] - mean) * (f[j+1] - mean);
        cov1 /= 63.0f;
        for (int j = 0; j < 62; j++) cov2 += (f[j] - mean) * (f[j+2] - mean);
        cov2 /= 62.0f;
        float ac1 = cov1 / (std*std);
        float ac2 = cov2 / (std*std);

        // Zero crossings of d1
        int zc = 0;
        for (int j = 0; j < 62; j++) if (d1[j] * d1[j+1] < 0.0f) zc++;

        // Assemble features
        feat[0] = mean;
        feat[1] = std;
        feat[2] = max_abs_d1;
        feat[3] = max_abs_d2;
        feat[4] = (float)spike_high;
        feat[5] = (float)spike_low;
        feat[6] = ac1;
        feat[7] = ac2;
        feat[8] = (float)zc;

        // Normalize
        for (int j = 0; j < 9; j++) feat[j] = (feat[j] - feat_mean[j]) / feat_std[j];

        // Linear classification
        scores[0] = b[0]; scores[1] = b[1];
        for (int j = 0; j < 9; j++) {
            scores[0] += feat[j] * W[j * 2 + 0];
            scores[1] += feat[j] * W[j * 2 + 1];
        }
        best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```