```hypothesis
Family feat-mlp: 16 handcrafted time-series features (mean, std, max, min, first/second diff stats, autocorrelations, energy, spike count, skewness, kurtosis, zero-crossings, mean absolute deviation) fed to a 1-hidden-layer MLP (16 ReLU units). These features directly target the three anomaly types (spike, level shift, frequency change) and the small MLP adds non-linearity. If dev accuracy does not exceed label-linear or inference cost exceeds ~10k instructions/item, the feature set or model capacity is insufficient.
```

```python
import json, math, struct, sys
import numpy as np

H = 16
F = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(x_bytes):
    x = x_bytes.astype(np.float32)
    feat = np.zeros(F, dtype=np.float32)
    mean = x.mean()
    feat[0] = mean
    std = x.std()
    feat[1] = std
    feat[2] = x.max()
    feat[3] = x.min()
    diff1 = x[1:] - x[:-1]
    abs_diff1 = np.abs(diff1)
    feat[4] = abs_diff1.max()
    feat[5] = abs_diff1.mean()
    diff2 = diff1[1:] - diff1[:-1]
    abs_diff2 = np.abs(diff2)
    feat[6] = abs_diff2.max()
    feat[7] = abs_diff2.mean()
    sum_x2 = np.sum(x*x)
    if sum_x2 > 0:
        feat[8] = np.sum(x[:-1] * x[1:]) / sum_x2
        feat[9] = np.sum(x[:-2] * x[2:]) / sum_x2
        feat[10] = np.sum(diff1*diff1) / sum_x2
    else:
        feat[8] = feat[9] = feat[10] = 0.0
    if std > 0:
        feat[11] = np.sum(np.abs(x - mean) > 3*std)
        z = (x - mean) / std
        feat[12] = np.mean(z**3)
        feat[13] = np.mean(z**4) - 3.0
    else:
        feat[11] = feat[12] = feat[13] = 0.0
    xc = x - mean
    feat[14] = np.sum((xc[:-1] * xc[1:]) < 0)
    feat[15] = np.mean(np.abs(xc))
    return feat

def main():
    card = json.load(open(sys.argv[1]))
    train_in = records(sys.argv[2])
    train_key = records(sys.argv[3])
    X_bytes = np.frombuffer(b"".join(train_in), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in train_key], dtype=np.int64)
    n = X_bytes.shape[0]
    C = card["classes"]
    feats = np.zeros((n, F), dtype=np.float32)
    for i in range(n):
        feats[i] = compute_features(X_bytes[i])
    feat_mean = feats.mean(axis=0).astype(np.float32)
    feat_std = feats.std(axis=0).astype(np.float32)
    feat_std[feat_std == 0] = 1.0
    Z = (feats - feat_mean) / feat_std
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = probs / len(yy)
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
    magic = 0x46454154
    out = struct.pack("<4i", magic, F, H, C)
    out += feat_mean.tobytes()
    out += feat_std.tobytes()
    out += W1.tobytes()
    out += b1.tobytes()
    out += W2.tobytes()
    out += b2.tobytes()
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

static void compute_features(const unsigned char *bytes, float *feat) {
    float x[64];
    for (int i = 0; i < 64; i++) x[i] = (float)bytes[i];
    float sum = 0.0f;
    for (int i = 0; i < 64; i++) sum += x[i];
    float mean = sum / 64.0f;
    feat[0] = mean;
    float var = 0.0f;
    for (int i = 0; i < 64; i++) { float d = x[i] - mean; var += d*d; }
    var /= 64.0f;
    float std = sqrtf(var);
    feat[1] = std;
    float maxv = x[0], minv = x[0];
    for (int i = 1; i < 64; i++) {
        if (x[i] > maxv) maxv = x[i];
        if (x[i] < minv) minv = x[i];
    }
    feat[2] = maxv; feat[3] = minv;
    float diff1[63], abs_diff1[63];
    for (int i = 0; i < 63; i++) {
        diff1[i] = x[i+1] - x[i];
        abs_diff1[i] = fabsf(diff1[i]);
    }
    float max_abs1 = abs_diff1[0];
    for (int i = 1; i < 63; i++) if (abs_diff1[i] > max_abs1) max_abs1 = abs_diff1[i];
    feat[4] = max_abs1;
    float sum_abs1 = 0.0f;
    for (int i = 0; i < 63; i++) sum_abs1 += abs_diff1[i];
    feat[5] = sum_abs1 / 63.0f;
    float diff2[62], abs_diff2[62];
    for (int i = 0; i < 62; i++) {
        diff2[i] = diff1[i+1] - diff1[i];
        abs_diff2[i] = fabsf(diff2[i]);
    }
    float max_abs2 = abs_diff2[0];
    for (int i = 1; i < 62; i++) if (abs_diff2[i] > max_abs2) max_abs2 = abs_diff2[i];
    feat[6] = max_abs2;
    float sum_abs2 = 0.0f;
    for (int i = 0; i < 62; i++) sum_abs2 += abs_diff2[i];
    feat[7] = sum_abs2 / 62.0f;
    float sum_x2 = 0.0f, sum_xx1 = 0.0f, sum_xx2 = 0.0f, sum_diff1_2 = 0.0f;
    for (int i = 0; i < 64; i++) sum_x2 += x[i]*x[i];
    for (int i = 0; i < 63; i++) { sum_xx1 += x[i]*x[i+1]; sum_diff1_2 += diff1[i]*diff1[i]; }
    for (int i = 0; i < 62; i++) sum_xx2 += x[i]*x[i+2];
    feat[8] = (sum_x2 > 0.0f) ? (sum_xx1 / sum_x2) : 0.0f;
    feat[9] = (sum_x2 > 0.0f) ? (sum_xx2 / sum_x2) : 0.0f;
    feat[10] = (sum_x2 > 0.0f) ? (sum_diff1_2 / sum_x2) : 0.0f;
    int spike_count = 0;
    if (std > 0.0f) {
        float threshold = 3.0f * std;
        for (int i = 0; i < 64; i++) if (fabsf(x[i] - mean) > threshold) spike_count++;
    }
    feat[11] = (float)spike_count;
    if (std > 0.0f) {
        float skew = 0.0f, kurt = 0.0f;
        for (int i = 0; i < 64; i++) {
            float z = (x[i] - mean) / std;
            skew += z*z*z;
            kurt += z*z*z*z;
        }
        feat[12] = skew / 64.0f;
        feat[13] = kurt / 64.0f - 3.0f;
    } else {
        feat[12] = feat[13] = 0.0f;
    }
    int zero_cross = 0;
    for (int i = 0; i < 63; i++) if ((x[i] - mean) * (x[i+1] - mean) < 0.0f) zero_cross++;
    feat[14] = (float)zero_cross;
    float mad = 0.0f;
    for (int i = 0; i < 64; i++) mad += fabsf(x[i] - mean);
    feat[15] = mad / 64.0f;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hdu = (uint32_t *)wbuf;
    uint32_t magic = hdu[0];
    int F = (int)hdu[1], H = (int)hdu[2], C = (int)hdu[3];
    if (magic != 0x46454154 || F != 16 || C != 2) { fprintf(stderr, "bad weights header\n"); return 3; }
    long expected = 16 + (long)F*4 + (long)F*4 + (long)F*H*4 + (long)H*4 + (long)H*C*4 + (long)C*4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    float *feat_mean = (float *)(wbuf + 16);
    float *feat_std = feat_mean + F;
    float *W1 = feat_std + F;
    float *b1 = W1 + (long)F * H;
    float *W2 = b1 + H;
    float *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16];
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        for (int j = 0; j < F; j++) feat[j] = (feat[j] - feat_mean[j]) / feat_std[j];
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int j = 0; j < F; j++) sum += feat[j] * W1[(long)j * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```