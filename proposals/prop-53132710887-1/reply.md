```hypothesis
Family: label-tsfeat (time-series feature extraction + small MLP). The 64-sample windows are quantized sinusoids with rare anomalies (spike, level shift, frequency change). Handcrafted features (mean, std, range, half-window stats, spike counts, diff stats, zero-crossings) capture these anomalies better than raw bytes. A 10-feature MLP (16 hidden ReLU) should beat linear on raw bytes (0.9695) and approach the best (0.9880) at far lower cost (est. <10k instructions/item). Failure: if features miss the frequency-change signature, accuracy stalls below 0.97.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
H = 16
D = 10

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(x):
    xf = x.astype(np.float32)
    mean = xf.mean()
    std = xf.std() + 1e-8
    max_val = xf.max()
    min_val = xf.min()
    range_val = max_val - min_val
    max_abs_dev = np.abs(xf - mean).max()
    half = 32
    mean_first = xf[:half].mean()
    mean_second = xf[half:].mean()
    mean_diff = mean_first - mean_second
    std_first = xf[:half].std()
    std_second = xf[half:].std()
    std_diff = std_first - std_second
    upper = mean + 2 * std
    lower = mean - 2 * std
    spike_up = np.sum(xf > upper).astype(np.float32)
    spike_down = np.sum(xf < lower).astype(np.float32)
    diff = xf[1:] - xf[:-1]
    mean_abs_diff = np.abs(diff).mean()
    centered = xf - mean
    zero_cross = np.sum((centered[:-1] * centered[1:]) < 0).astype(np.float32)
    zero_cross_rate = zero_cross / 63.0
    feats = np.array([mean, std, range_val, max_abs_dev, mean_diff, std_diff,
                      spike_up, spike_down, mean_abs_diff, zero_cross_rate], dtype=np.float32)
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]
    C = card["classes"]
    assert C == 2
    F = np.zeros((n, D), dtype=np.float32)
    for i in range(n):
        F[i] = extract_features(X_bytes[i])
    f_mean = F.mean(axis=0)
    f_std = F.std(axis=0) + 1e-8
    F_norm = (F - f_mean) / f_std
    rng = np.random.default_rng(SEED)
    W1 = (rng.normal(0, math.sqrt(2.0 / D), size=(D, H))).astype(np.float32)
    b1 = np.zeros(H, dtype=np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / H), size=(H, C))).astype(np.float32)
    b2 = np.zeros(C, dtype=np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = F_norm[idx], y[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(axis=0)
            gh = g @ W2.T
            gh[a <= 0] = 0
            grad_W1 = z.T @ gh + L2 * W1
            grad_b1 = gh.sum(axis=0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    magic = 0x54534646
    out = struct.pack("<4i", magic, D, H, C)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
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

static void compute_features(const unsigned char *x, float *feat) {
    float xf[64];
    for (int i = 0; i < 64; i++) xf[i] = (float)x[i];
    float mean = 0.0f;
    for (int i = 0; i < 64; i++) mean += xf[i];
    mean /= 64.0f;
    float var = 0.0f;
    for (int i = 0; i < 64; i++) {
        float d = xf[i] - mean;
        var += d * d;
    }
    float std = sqrtf(var / 64.0f) + 1e-8f;
    float max_val = xf[0], min_val = xf[0];
    for (int i = 1; i < 64; i++) {
        if (xf[i] > max_val) max_val = xf[i];
        if (xf[i] < min_val) min_val = xf[i];
    }
    float range_val = max_val - min_val;
    float max_abs_dev = 0.0f;
    for (int i = 0; i < 64; i++) {
        float d = fabsf(xf[i] - mean);
        if (d > max_abs_dev) max_abs_dev = d;
    }
    float mean_first = 0.0f, mean_second = 0.0f;
    for (int i = 0; i < 32; i++) mean_first += xf[i];
    for (int i = 32; i < 64; i++) mean_second += xf[i];
    mean_first /= 32.0f; mean_second /= 32.0f;
    float mean_diff = mean_first - mean_second;
    float var_first = 0.0f, var_second = 0.0f;
    for (int i = 0; i < 32; i++) {
        float d = xf[i] - mean_first;
        var_first += d * d;
    }
    for (int i = 32; i < 64; i++) {
        float d = xf[i] - mean_second;
        var_second += d * d;
    }
    float std_first = sqrtf(var_first / 32.0f);
    float std_second = sqrtf(var_second / 32.0f);
    float std_diff = std_first - std_second;
    float upper = mean + 2.0f * std;
    float lower = mean - 2.0f * std;
    float spike_up = 0.0f, spike_down = 0.0f;
    for (int i = 0; i < 64; i++) {
        if (xf[i] > upper) spike_up += 1.0f;
        if (xf[i] < lower) spike_down += 1.0f;
    }
    float diff[63];
    float mean_abs_diff = 0.0f;
    for (int i = 0; i < 63; i++) {
        diff[i] = xf[i+1] - xf[i];
        mean_abs_diff += fabsf(diff[i]);
    }
    mean_abs_diff /= 63.0f;
    float centered[64];
    for (int i = 0; i < 64; i++) centered[i] = xf[i] - mean;
    float zero_cross = 0.0f;
    for (int i = 0; i < 63; i++) {
        if (centered[i] * centered[i+1] < 0.0f) zero_cross += 1.0f;
    }
    float zero_cross_rate = zero_cross / 63.0f;

    feat[0] = mean;
    feat[1] = std;
    feat[2] = range_val;
    feat[3] = max_abs_dev;
    feat[4] = mean_diff;
    feat[5] = std_diff;
    feat[6] = spike_up;
    feat[7] = spike_down;
    feat[8] = mean_abs_diff;
    feat[9] = zero_cross_rate;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x54534646) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int D = hd[1], H = hd[2], C = hd[3];
    if (D != 10 || H != 16 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 16 + (long)D * 4 * 2 + (long)D * H * 4 + H * 4 + (long)H * C * 4 + C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *f_mean = (const float *)(hd + 4);
    const float *f_std = f_mean + D;
    const float *W1 = f_std + D;
    const float *b1 = W1 + (long)D * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[10];
    float hidden[16];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        for (int j = 0; j < D; j++) {
            feat[j] = (feat[j] - f_mean[j]) / f_std[j];
        }
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int j = 0; j < D; j++) {
                sum += feat[j] * W1[(long)j * H + h];
            }
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) {
                sum += hidden[h] * W2[(long)h * C + c];
            }
            logits[c] = sum;
        }
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```