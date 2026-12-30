```hypothesis
Family: label-featmlp (feature-based MLP on 11 temporal statistics).
Why: Anomalies (spikes, level shifts, frequency changes) produce distinct signatures in max-difference, autocorrelation, half-window mean difference, and second-difference energy that a per-byte linear model cannot capture. An 11-feature MLP (H=16) adds only ~200 FLOPs/item after O(64) feature extraction, staying well below label-linear's cost while modeling non-linear interactions.
Failure: Dev accuracy ≤ label-linear or instructions/item > 2× label-linear.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (will be tuned on last 20% of train.in)
H_CANDIDATES = [8, 16, 32]
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
MAGIC = 0x46454154  # "FEAT"
N_FEAT = 11


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(X_bytes):
    """X_bytes: (n, 64) uint8 -> (n, 11) float32 features."""
    n = X_bytes.shape[0]
    # Convert to physical units: (byte/255)*8 - 4
    X = X_bytes.astype(np.float32) * (8.0 / 255.0) - 4.0
    feats = np.zeros((n, N_FEAT), dtype=np.float32)

    mean = X.mean(axis=1)
    feats[:, 0] = mean
    feats[:, 1] = X.std(axis=1)                 # population std
    feats[:, 2] = X.max(axis=1) - X.min(axis=1)

    diff = np.diff(X, axis=1)                   # (n, 63)
    feats[:, 3] = np.abs(diff).max(axis=1)
    feats[:, 4] = np.abs(diff).mean(axis=1)

    centered = X - mean[:, None]
    denom = (centered ** 2).sum(axis=1) + 1e-8
    feats[:, 5] = (centered[:, :-1] * centered[:, 1:]).sum(axis=1) / denom   # autocorr lag 1
    feats[:, 6] = (centered[:, :-2] * centered[:, 2:]).sum(axis=1) / denom   # autocorr lag 2

    second_diff = X[:, 2:] - 2 * X[:, 1:-1] + X[:, :-2]   # (n, 62)
    feats[:, 7] = (second_diff ** 2).mean(axis=1)

    feats[:, 8] = X[:, :32].mean(axis=1) - X[:, 32:].mean(axis=1)  # half-window mean diff
    feats[:, 9] = X.max(axis=1) - mean
    feats[:, 10] = mean - X.min(axis=1)

    return feats


def train_mlp(feats, y, H, rng, n_epochs):
    n, k = feats.shape
    C = 2
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(n_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = feats[idx], y[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = probs / len(yy)
            gh = g @ W2.T * (a > 0)
            grads = [
                z.T @ gh + L2 * W1,
                gh.sum(0),
                h.T @ g + L2 * W2,
                g.sum(0)
            ]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return params


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Last 20% for validation (file order)
    val_size = n // 5
    train_idx = np.arange(n - val_size)
    val_idx = np.arange(n - val_size, n)

    feats = compute_features(X_bytes)
    mean_feat = feats[train_idx].mean(axis=0)
    std_feat = feats[train_idx].std(axis=0) + 1e-8
    feats_norm = (feats - mean_feat) / std_feat

    rng = np.random.default_rng(SEED)
    best_H = H_CANDIDATES[0]
    best_val_acc = -1.0
    best_params = None

    # Hyperparameter search on validation split
    for H in H_CANDIDATES:
        params = train_mlp(feats_norm[train_idx], y[train_idx], H, rng,
                           min(50, math.ceil(SAMPLES / len(train_idx))))
        W1, b1, W2, b2 = params
        # Validate
        a = feats_norm[val_idx] @ W1 + b1
        h = np.maximum(a, 0)
        logits = h @ W2 + b2
        preds = logits.argmax(axis=1)
        val_acc = (preds == y[val_idx]).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_H = H
            best_params = [p.copy() for p in params]

    # Retrain on all data with best_H
    final_params = train_mlp(feats_norm, y, best_H, rng,
                             min(MAX_EPOCHS, math.ceil(SAMPLES / n)))
    W1, b1, W2, b2 = final_params

    # Write weights.bin
    d = card["input"]["bytes"]
    C = card["classes"]
    out = struct.pack("<5i", MAGIC, d, N_FEAT, best_H, C)
    out += mean_feat.astype("<f4").tobytes()
    out += std_feat.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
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
    if (nw < 20 || hd[0] != 0x46454154) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], n_feat = hd[2], H = hd[3], C = hd[4];
    if (d != 64 || n_feat != 11 || C != 2 || H <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * (2 * n_feat + H * (n_feat + 1 + C) + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean_feat = (const float *)(hd + 5);
    const float *std_feat  = mean_feat + n_feat;
    const float *W1        = std_feat + n_feat;
    const float *b1        = W1 + (long)n_feat * H;
    const float *W2        = b1 + H;
    const float *b2        = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *feat = malloc(sizeof(float) * n_feat);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    float samples[64];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Convert bytes to float in [-4, 4]
        float sum = 0.0f, sum_sq = 0.0f;
        float min_val = 1e9f, max_val = -1e9f;
        for (int j = 0; j < d; j++) {
            float v = xi[j] * (8.0f / 255.0f) - 4.0f;
            samples[j] = v;
            sum += v;
            sum_sq += v * v;
            if (v < min_val) min_val = v;
            if (v > max_val) max_val = v;
        }
        float mean = sum / d;
        float variance = sum_sq / d - mean * mean;
        float std = sqrtf(variance > 0 ? variance : 0);

        // Feature 0: mean
        feat[0] = mean;
        // Feature 1: std
        feat[1] = std;
        // Feature 2: range
        feat[2] = max_val - min_val;

        // First differences
        float max_abs_diff = 0.0f, sum_abs_diff = 0.0f;
        for (int j = 0; j < d - 1; j++) {
            float diff = samples[j + 1] - samples[j];
            float ad = fabsf(diff);
            if (ad > max_abs_diff) max_abs_diff = ad;
            sum_abs_diff += ad;
        }
        feat[3] = max_abs_diff;
        feat[4] = sum_abs_diff / (d - 1);

        // Centered for autocorrelations
        float centered[64];
        float denom = 0.0f;
        for (int j = 0; j < d; j++) {
            centered[j] = samples[j] - mean;
            denom += centered[j] * centered[j];
        }
        if (denom < 1e-8f) denom = 1e-8f;

        // Autocorr lag 1
        float ac1 = 0.0f;
        for (int j = 0; j < d - 1; j++) ac1 += centered[j] * centered[j + 1];
        feat[5] = ac1 / denom;

        // Autocorr lag 2
        float ac2 = 0.0f;
        for (int j = 0; j < d - 2; j++) ac2 += centered[j] * centered[j + 2];
        feat[6] = ac2 / denom;

        // Second difference energy
        float sec_diff_energy = 0.0f;
        for (int j = 0; j < d - 2; j++) {
            float sd = samples[j + 2] - 2.0f * samples[j + 1] + samples[j];
            sec_diff_energy += sd * sd;
        }
        feat[7] = sec_diff_energy / (d - 2);

        // Half-window mean diff
        float sum_first = 0.0f, sum_second = 0.0f;
        for (int j = 0; j < 32; j++) sum_first += samples[j];
        for (int j = 32; j < 64; j++) sum_second += samples[j];
        feat[8] = sum_first / 32.0f - sum_second / 32.0f;

        // Max - mean, mean - min
        feat[9] = max_val - mean;
        feat[10] = mean - min_val;

        // Normalize features
        for (int f = 0; f < n_feat; f++) {
            feat[f] = (feat[f] - mean_feat[f]) / std_feat[f];
        }

        // MLP forward: hidden = ReLU(feat @ W1 + b1)
        for (int h = 0; h < H; h++) hidden[h] = b1[h];
        for (int f = 0; f < n_feat; f++) {
            const float *w = W1 + (long)f * H;
            float v = feat[f];
            for (int h = 0; h < H; h++) hidden[h] += v * w[h];
        }
        for (int h = 0; h < H; h++) if (hidden[h] < 0.0f) hidden[h] = 0.0f;

        // Logits = hidden @ W2 + b2
        logits[0] = b2[0]; logits[1] = b2[1];
        for (int h = 0; h < H; h++) {
            float hv = hidden[h];
            logits[0] += hv * W2[(long)h * C + 0];
            logits[1] += hv * W2[(long)h * C + 1];
        }

        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```