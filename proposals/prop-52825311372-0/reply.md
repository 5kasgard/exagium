```hypothesis
Family: label-tsfeat (temporal-feature linear). Anomalies are temporal patterns (spike, level shift, frequency change) that per-byte linear models ignore. A logistic regression on 12 hand-crafted features (mean, std, max deviation, spike count, diff stats, zero-crossings, autocorrelations) captures these with O(64) work per item. If dev accuracy does not beat label-linear by >1%, the feature set is insufficient for this task.
```

```python
"""label-tsfeat: temporal-feature linear model for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Exports: magic 0x5453464C, F, C, feat_mean[F], feat_std[F], W[F*C], b[C] (all float32 LE)."""
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x5453464C  # 'TSFL'
F = 12  # number of features

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    feat = np.zeros((n, F), dtype=np.float64)
    x = X.astype(np.float64)
    for i in range(n):
        xi = x[i]
        mu = xi.mean()
        sd = xi.std()
        if sd == 0:
            sd = 1.0
        diff = xi[1:] - xi[:-1]  # 63
        feat[i, 0] = mu
        feat[i, 1] = sd
        feat[i, 2] = xi.max()
        feat[i, 3] = xi.min()
        feat[i, 4] = np.abs(xi - mu).max()
        feat[i, 5] = np.sum(np.abs(xi - mu) > 3 * sd)
        feat[i, 6] = diff.mean()
        feat[i, 7] = diff.std()
        feat[i, 8] = np.sum(diff[:-1] * diff[1:] < 0) / 63.0
        # autocorr lag 1
        xc = xi - mu
        var = np.sum(xc * xc)
        if var > 0:
            feat[i, 9] = np.sum(xc[:-1] * xc[1:]) / var
            feat[i, 10] = np.sum(xc[:-2] * xc[2:]) / var
        else:
            feat[i, 9] = 0.0
            feat[i, 10] = 0.0
        feat[i, 11] = np.sum(diff * diff)
    return feat

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]

    # Feature extraction
    Z = compute_features(X_bytes)  # (n, F) float64

    # Normalize features using training statistics
    feat_mean = Z.mean(axis=0)
    feat_std = Z.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    Zn = (Z - feat_mean) / feat_std  # (n, F) float64
    Zn = Zn.astype(np.float32)

    # Train logistic regression (linear, no hidden layer)
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Zn[idx], y[idx]
            # softmax gradient
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Export weights
    out = struct.pack("<4i", MAGIC, F, 0, C)  # H=0 for linear
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-tsfeat infer: ./infer weights.bin in.rec N
 * Computes 12 temporal features per 64-byte window, normalizes, linear classification. */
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
    if (nw < 16 || hd[0] != 0x5453464C) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (H != 0 || C < 1 || C > 256 || F != 12) { fprintf(stderr, "bad weights config\n"); return 3; }
    long expected = 16 + 4L * (F + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *feat_mean = (const float *)(hd + 4);
    const float *feat_std = feat_mean + F;
    const float *W = feat_std + F;
    const float *b = W + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[12], zn[12], scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Convert to float
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];

        // Feature computation (matching train.py exactly)
        float mu = 0.0f;
        for (int j = 0; j < 64; j++) mu += xf[j];
        mu /= 64.0f;

        float sd2 = 0.0f;
        for (int j = 0; j < 64; j++) { float d = xf[j] - mu; sd2 += d * d; }
        float sd = sqrtf(sd2 / 64.0f);
        if (sd == 0.0f) sd = 1.0f;

        float xmax = xf[0], xmin = xf[0];
        for (int j = 1; j < 64; j++) {
            if (xf[j] > xmax) xmax = xf[j];
            if (xf[j] < xmin) xmin = xf[j];
        }

        float max_abs_dev = 0.0f;
        int spike_count = 0;
        for (int j = 0; j < 64; j++) {
            float dev = fabsf(xf[j] - mu);
            if (dev > max_abs_dev) max_abs_dev = dev;
            if (dev > 3.0f * sd) spike_count++;
        }

        float diff[63];
        float diff_mean = 0.0f;
        for (int j = 0; j < 63; j++) {
            diff[j] = xf[j+1] - xf[j];
            diff_mean += diff[j];
        }
        diff_mean /= 63.0f;

        float diff_sd2 = 0.0f;
        for (int j = 0; j < 63; j++) { float d = diff[j] - diff_mean; diff_sd2 += d * d; }
        float diff_sd = sqrtf(diff_sd2 / 63.0f);

        int zero_cross = 0;
        for (int j = 0; j < 62; j++) if (diff[j] * diff[j+1] < 0.0f) zero_cross++;

        float xc[64];
        float var = 0.0f;
        for (int j = 0; j < 64; j++) { xc[j] = xf[j] - mu; var += xc[j] * xc[j]; }

        float ac1 = 0.0f, ac2 = 0.0f;
        if (var > 0.0f) {
            for (int j = 0; j < 63; j++) ac1 += xc[j] * xc[j+1];
            for (int j = 0; j < 62; j++) ac2 += xc[j] * xc[j+2];
            ac1 /= var; ac2 /= var;
        }

        float diff_energy = 0.0f;
        for (int j = 0; j < 63; j++) diff_energy += diff[j] * diff[j];

        feat[0] = mu;
        feat[1] = sd;
        feat[2] = xmax;
        feat[3] = xmin;
        feat[4] = max_abs_dev;
        feat[5] = (float)spike_count;
        feat[6] = diff_mean;
        feat[7] = diff_sd;
        feat[8] = (float)zero_cross / 63.0f;
        feat[9] = ac1;
        feat[10] = ac2;
        feat[11] = diff_energy;

        // Normalize
        for (int f = 0; f < F; f++) {
            zn[f] = (feat[f] - feat_mean[f]) / feat_std[f];
        }

        // Linear scores
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int f = 0; f < F; f++) sum += zn[f] * W[(long)f * C + c];
            scores[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```