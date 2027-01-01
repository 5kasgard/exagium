```hypothesis
We propose a feature-based logistic regression family "anomlog" that extracts 10 statistical features (mean, std, max abs diff1, max abs diff2, min, max, sign changes, autocorr lags 1-3) from each 64-byte window. These features are tailored to detect spikes, level shifts, and frequency changes in noisy sinusoids. Training uses Adam with L2 regularization on the feature matrix. If dev accuracy does not exceed 0.988 (current best) at similar or lower cost, the approach fails.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
SAMPLES = 600000

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def extract_features(X_bytes):
    n, d = X_bytes.shape
    assert d == 64
    X = X_bytes.astype(np.float32)
    mean = X.mean(axis=1)
    std = X.std(axis=1)
    diff1 = np.diff(X, axis=1)
    max_abs_diff1 = np.abs(diff1).max(axis=1)
    diff2 = np.diff(diff1, axis=1)
    max_abs_diff2 = np.abs(diff2).max(axis=1)
    min_val = X.min(axis=1)
    max_val = X.max(axis=1)
    sign_changes = ((diff1[:, :-1] * diff1[:, 1:]) < 0).sum(axis=1).astype(np.float32)
    X_centered = X - mean[:, None]
    denom = (X_centered**2).sum(axis=1)
    acf1 = np.where(denom > 0, (X_centered[:, :-1] * X_centered[:, 1:]).sum(axis=1) / denom, 0.0)
    acf2 = np.where(denom > 0, (X_centered[:, :-2] * X_centered[:, 2:]).sum(axis=1) / denom, 0.0)
    acf3 = np.where(denom > 0, (X_centered[:, :-3] * X_centered[:, 3:]).sum(axis=1) / denom, 0.0)
    feats = np.column_stack([mean, std, max_abs_diff1, max_abs_diff2, min_val, max_val, sign_changes, acf1, acf2, acf3])
    return feats.astype(np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]
    Z = extract_features(X_bytes)
    n, k = Z.shape
    rng = np.random.default_rng(SEED)
    W = np.zeros((k, C), np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z, yy = Z[idx], y[idx]
            scores = z @ W + b
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = probs / len(yy)
            grad_W = z.T @ grad + L2 * W
            grad_b = grad.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
    magic = 0x414E4F4D
    out = struct.pack("<3I", magic, k, C)
    for c in range(C):
        out += struct.pack("<f", b[c])
        out += W[:, c].astype("<f4").tobytes()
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

static void compute_features(const unsigned char *bytes, float *feats) {
    float sum = 0.0f, sum2 = 0.0f;
    for (int i = 0; i < 64; i++) {
        float v = (float)bytes[i];
        sum += v;
        sum2 += v * v;
    }
    float mean = sum / 64.0f;
    float variance = sum2 / 64.0f - mean * mean;
    float std = variance > 0.0f ? sqrtf(variance) : 0.0f;
    feats[0] = mean;
    feats[1] = std;

    float max_abs_diff1 = 0.0f;
    float max_abs_diff2 = 0.0f;
    float min_val = 255.0f, max_val = 0.0f;
    float prev_diff = 0.0f;
    int sign_changes = 0;
    for (int i = 0; i < 64; i++) {
        float v = (float)bytes[i];
        if (v < min_val) min_val = v;
        if (v > max_val) max_val = v;
        if (i < 63) {
            float diff = (float)bytes[i+1] - v;
            float ad = fabsf(diff);
            if (ad > max_abs_diff1) max_abs_diff1 = ad;
            if (i > 0) {
                float diff2 = diff - prev_diff;
                float ad2 = fabsf(diff2);
                if (ad2 > max_abs_diff2) max_abs_diff2 = ad2;
                if (prev_diff * diff < 0.0f) sign_changes++;
            }
            prev_diff = diff;
        }
    }
    feats[2] = max_abs_diff1;
    feats[3] = max_abs_diff2;
    feats[4] = min_val;
    feats[5] = max_val;
    feats[6] = (float)sign_changes;

    float centered[64];
    float denom = 0.0f;
    for (int i = 0; i < 64; i++) {
        centered[i] = (float)bytes[i] - mean;
        denom += centered[i] * centered[i];
    }
    auto acf = [&](int lag) -> float {
        if (denom == 0.0f) return 0.0f;
        float num = 0.0f;
        for (int i = 0; i + lag < 64; i++) num += centered[i] * centered[i + lag];
        return num / denom;
    };
    feats[7] = acf(1);
    feats[8] = acf(2);
    feats[9] = acf(3);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_features = hd[1];
    int C = hd[2];
    if (C != 2 || n_features != 10) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12 + (long)C * (1 + n_features) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    float *weights = (float *)(wb + 12);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feats[10];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feats);
        float best_score = -1e30f;
        unsigned char best_class = 0;
        for (int c = 0; c < C; c++) {
            float score = weights[c * (1 + n_features)];
            for (int f = 0; f < n_features; f++) score += feats[f] * weights[c * (1 + n_features) + 1 + f];
            if (score > best_score) { best_score = score; best_class = (unsigned char)c; }
        }
        put_rec(stdout, &best_class, 1);
    }
    return 0;
}
```