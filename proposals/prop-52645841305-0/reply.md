```hypothesis
The anomaly types (spike ±8σ, level shift +6σ, frequency change) produce distinct signatures in spectral and temporal statistics. A fixed 16-feature vector (moments, half-window stats, differences, DFT magnitudes 1–4, high-frequency energy, zero-crossings, lag-1 autocorrelation) captures these; a small 16→16→2 MLP on z-scored features should beat linear accuracy at ~20k instructions/item. Failure would indicate features are insufficient or MLP overfits the 4k training windows.
```

```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
HIDDEN = 16
MAGIC = 0x54534645  # "TSFE" little-endian

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X_bytes):
    # X_bytes: (n, 64) uint8
    n = X_bytes.shape[0]
    # dequantize to [-4, 4]
    X = (X_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0  # (n,64)
    # precompute DFT tables for k=1..4
    k_idx = np.arange(1, 5, dtype=np.float32)[:, None]   # (4,1)
    n_idx = np.arange(64, dtype=np.float32)[None, :]     # (1,64)
    angle = 2 * np.pi * k_idx * n_idx / 64.0
    cos_table = np.cos(angle).astype(np.float32)          # (4,64)
    sin_table = -np.sin(angle).astype(np.float32)         # (4,64) negative for DFT
    # DFT magnitudes
    re = X @ cos_table.T                                  # (n,4)
    im = X @ sin_table.T
    mag = np.sqrt(re*re + im*im)                          # (n,4)
    # Nyquist (k=32)
    alt = np.where(np.arange(64) % 2 == 0, 1.0, -1.0).astype(np.float32)
    X32 = np.sum(X * alt, axis=1)                         # (n,)
    # basic stats
    mean = X.mean(axis=1)
    std = X.std(axis=1)
    max_abs_dev = np.max(np.abs(X - mean[:, None]), axis=1)
    # half-window
    mean_first = X[:, :32].mean(axis=1)
    mean_second = X[:, 32:].mean(axis=1)
    std_first = X[:, :32].std(axis=1)
    std_second = X[:, 32:].std(axis=1)
    # differences
    diff1 = np.diff(X, axis=1)
    max_abs_diff1 = np.max(np.abs(diff1), axis=1)
    diff2 = np.diff(diff1, axis=1)
    max_abs_diff2 = np.max(np.abs(diff2), axis=1)
    # spectral energy
    total_ms = np.mean(X*X, axis=1)
    dc_ms = mean*mean
    nyquist_ms = (X32/64.0)**2
    low_ms = 2.0 * np.sum(mag*mag, axis=1) / (64.0*64.0)
    high_ms = total_ms - dc_ms - nyquist_ms - low_ms
    high_ms = np.maximum(high_ms, 0.0)
    # zero crossing rate
    centered = X - mean[:, None]
    sign = np.sign(centered)
    zero_cross = np.mean(np.diff(sign, axis=1) != 0, axis=1)
    # autocorr lag 1
    num = np.sum(centered[:, :-1] * centered[:, 1:], axis=1)
    den = np.sum(centered*centered, axis=1)
    autocorr_1 = np.where(den > 0, num/den, 0.0)
    # stack features: 16
    feats = np.stack([
        mean, std, max_abs_dev,
        mean_first, mean_second, std_first, std_second,
        max_abs_diff1, max_abs_diff2,
        mag[:,0], mag[:,1], mag[:,2], mag[:,3],
        high_ms, zero_cross, autocorr_1
    ], axis=1).astype(np.float32)
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]
    # features
    feats = compute_features(X_bytes)          # (n,16)
    # normalize
    feat_mean = feats.mean(axis=0)
    feat_std = feats.std(axis=0) + 1e-8
    feats_norm = (feats - feat_mean) / feat_std
    # MLP init
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (16, HIDDEN)) * math.sqrt(6.0 / 16)).astype(np.float32)
    b1 = np.zeros(HIDDEN, np.float32)
    W2 = (rng.uniform(-1, 1, (HIDDEN, C)) * math.sqrt(6.0 / HIDDEN)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, (SAMPLES + n - 1) // n)
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = feats_norm[idx]
            yy = y[idx]
            # forward
            z = x @ W1 + b1
            h = np.maximum(z, 0)
            logits = h @ W2 + b2
            # softmax grad
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            g = probs
            g[np.arange(len(yy)), yy] -= 1.0
            g /= len(yy)
            # backprop
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(axis=0)
            grad_h = g @ W2.T
            grad_z = grad_h * (z > 0)
            grad_W1 = x.T @ grad_z + L2 * W1
            grad_b1 = grad_z.sum(axis=0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            # adam
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9**t)
                v_hat = v / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    # save weights
    out = struct.pack("<4i", MAGIC, 16, HIDDEN, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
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

#define MAGIC 0x54534645
#define D 16
#define H 16
#define C 2
#define M_PI 3.14159265358979323846f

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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t*)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != MAGIC || hd[1] != D || hd[2] != H || hd[3] != C) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    long expected = 16 + 4L*(D + D + D*H + H + H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    const float *feat_mean = (const float*)(hd + 4);
    const float *feat_std  = feat_mean + D;
    const float *W1 = feat_std + D;
    const float *b1 = W1 + D*H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + H*C;

    // precompute DFT tables for k=1..4
    float cos_table[4][64], sin_table[4][64];
    for (int k = 0; k < 4; k++) {
        for (int n = 0; n < 64; n++) {
            float angle = 2 * M_PI * (k+1) * n / 64.0f;
            cos_table[k][n] = cosf(angle);
            sin_table[k][n] = -sinf(angle);
        }
    }
    float alt[64];
    for (int n = 0; n < 64; n++) alt[n] = (n%2==0) ? 1.0f : -1.0f;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[D], feat_norm[D], hidden[H], logits[C];

    for (long i = 0; i < N; i++)