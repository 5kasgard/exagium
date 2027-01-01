```hypothesis
Fixed random convolutional features with global max pooling capture temporal anomalies (spikes, level shifts, frequency changes) better than per-byte linear models. A small linear head on 24 pooled features should exceed 0.98 accuracy with ~10k instructions/item. Failure would be accuracy ≤0.97 or weight-size mismatch.
```

```python
import json, math, struct, sys
import numpy as np

# Fixed architecture
KERNEL_SIZES = [3, 5, 7]
N_FILTERS_PER_SIZE = 8
N_FEATURES = sum(KERNEL_SIZES) * N_FILTERS_PER_SIZE // 3  # 24
FILTER_SEED = 12345
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X_norm, filters, kernel_sizes):
    """X_norm: (n, 64) float32. Returns (n, n_features) float32."""
    n = X_norm.shape[0]
    feats = np.zeros((n, N_FEATURES), dtype=np.float32)
    idx = 0
    f_idx = 0
    for ks in kernel_sizes:
        for _ in range(N_FILTERS_PER_SIZE):
            filt = filters[f_idx]
            f_idx += 1
            # valid convolution
            out_len = 64 - ks + 1
            conv = np.zeros((n, out_len), dtype=np.float32)
            for t in range(out_len):
                conv[:, t] = np.dot(X_norm[:, t:t+ks], filt)
            relu = np.maximum(conv, 0.0)
            feats[:, idx] = relu.max(axis=1)
            idx += 1
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X.shape

    # Per-byte normalization on full train set
    X_f64 = X.astype(np.float64)
    mean = X_f64.mean(axis=0)
    std = X_f64.std(axis=0)
    std[std == 0] = 1.0
    X_norm = ((X_f64 - mean) / std).astype(np.float32)

    # Fixed random filters
    rng_filt = np.random.default_rng(FILTER_SEED)
    filters = []
    for ks in KERNEL_SIZES:
        for _ in range(N_FILTERS_PER_SIZE):
            filters.append(rng_filt.normal(0, 1, ks).astype(np.float32))

    # Extract features
    Z = extract_features(X_norm, filters, KERNEL_SIZES)
    n, k = Z.shape

    # Linear classifier init
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            scores = z @ W + b
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = (probs / len(yy)).astype(np.float32)
            grads = [z.T @ grad + L2 * W, grad.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights.bin
    # Magic: 0x46454154 ("FEAT")
    # int32: magic, n_features, n_classes, n_bytes
    # float32: mean[64], std[64]
    # float32: filters flat (120)
    # float32: W[k*C], b[C]
    flat_filters = np.concatenate(filters).astype(np.float32)
    out = struct.pack("<4i", 0x46454154, N_FEATURES, C, d)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += flat_filters.tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x46454154) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_features = hd[1], C = hd[2], d = hd[3];
    if (d != 64 || n_features != 24 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }

    float *ptr = (float *)(hd + 4);
    float *mean = ptr; ptr += d;
    float *std = ptr; ptr += d;
    float *filters = ptr; ptr += 120;  // 8*(3+5+7)
    float *W = ptr; ptr += n_features * C;
    float *b = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * n_features);
    float *scores = malloc(sizeof(float) * C);
    float x_norm[64];
    int kernel_sizes[24] = {3,3,3,3,3,3,3,3,5,5,5,5,5,5,5,5,7,7,7,7,7,7,7,7};

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) x_norm[j] = (xi[j] - mean[j]) / std[j];

        int f_idx = 0, feat_idx = 0;
        for (int ks_idx = 0; ks_idx < 3; ks_idx++) {
            int ks = KERNEL_SIZES[ks_idx];
            for (int f = 0; f < N_FILTERS_PER_SIZE; f++) {
                const float *filt = filters + f_idx;
                f_idx += ks;
                int out_len = 64 - ks + 1;
                float max_val = -1e30f;
                for (int t = 0; t < out_len; t++) {
                    float sum = 0.0f;
                    for (int kk = 0; kk < ks; kk++) sum += x_norm[t + kk] * filt[kk];
                    if (sum > max_val) max_val = sum;
                }
                feat[feat_idx++] = max_val > 0.0f ? max_val : 0.0f;
            }
        }

        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int f = 0; f < n_features; f++) {
            float fv = feat[f];
            for (int c = 0; c < C; c++) scores[c] += fv * W[f * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```