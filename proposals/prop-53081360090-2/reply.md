```hypothesis
The anomaly task involves detecting injected spikes, level shifts, or frequency changes in 64-sample quantized sinusoids. A small feature-based MLP should excel: handcrafted time-series features (statistics, differences, autocorrelation, and a few DFT magnitudes) capture the anomaly signatures, and a 16-unit hidden layer adds nonlinear separation. This family avoids per-byte tables, reducing weights size and inference cost. If dev accuracy falls below label-linear (~0.97) or instructions exceed 10k/item, the approach fails.
```

```python
import json, math, struct, sys
import numpy as np

# Fixed hyperparameters (chosen a priori, no tuning split used)
H = 16
SEED, LR, L2, BATCH, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 100
DFT_K = 8          # number of DFT frequencies (k=1..8)
D = 22             # total feature dimension

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    # Convert to float centered at zero, range ~[-1, 1]
    x = (X.astype(np.float32) - 127.5) / 127.5
    feats = np.zeros((n, D), dtype=np.float32)
    # Precompute DFT basis
    t = np.arange(64, dtype=np.float32)
    cos_basis = np.zeros((DFT_K, 64), dtype=np.float32)
    sin_basis = np.zeros((DFT_K, 64), dtype=np.float32)
    for k in range(1, DFT_K+1):
        angle = 2 * np.pi * k * t / 64
        cos_basis[k-1] = np.cos(angle)
        sin_basis[k-1] = np.sin(angle)
    for i in range(n):
        xi = x[i]
        f = 0
        # 1. Basic statistics
        mean = xi.mean()
        var = xi.var()
        std = math.sqrt(var) if var > 0 else 1.0
        feats[i, f] = mean; f += 1
        feats[i, f] = var; f += 1
        # skewness
        m3 = ((xi - mean) ** 3).mean()
        feats[i, f] = m3 / (std ** 3) if std > 0 else 0; f += 1
        # kurtosis (excess)
        m4 = ((xi - mean) ** 4).mean()
        feats[i, f] = m4 / (var ** 2) - 3 if var > 0 else 0; f += 1
        feats[i, f] = xi.min(); f += 1
        feats[i, f] = xi.max(); f += 1
        # zero crossings (after removing mean)
        zc = ((xi[:-1] - mean) * (xi[1:] - mean) < 0).sum()
        feats[i, f] = zc; f += 1
        # autocorrelation lag 1
        acf1 = (xi[:-1] * xi[1:]).sum() / (xi * xi).sum() if (xi * xi).sum() > 0 else 0
        feats[i, f] = acf1; f += 1
        # first differences
        d1 = xi[1:] - xi[:-1]
        feats[i, f] = d1.mean(); f += 1
        feats[i, f] = d1.var(); f += 1
        feats[i, f] = np.abs(d1).max(); f += 1
        # second differences
        d2 = d1[1:] - d1[:-1]
        feats[i, f] = d2.mean(); f += 1
        feats[i, f] = d2.var(); f += 1
        feats[i, f] = np.abs(d2).max(); f += 1
        # DFT magnitudes for k=1..8
        for k in range(DFT_K):
            real = np.dot(xi, cos_basis[k])
            imag = np.dot(xi, sin_basis[k])
            feats[i, f] = math.sqrt(real*real + imag*imag); f += 1
        assert f == D
    return feats, cos_basis, sin_basis

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]

    # Feature extraction
    F, cos_basis, sin_basis = extract_features(X)
    # Normalize features (z-score on training set)
    feat_mean = F.mean(axis=0)
    feat_std = F.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    F_norm = (F - feat_mean) / feat_std

    # MLP initialization
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (D, H)) * math.sqrt(6.0 / D)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    for _ in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z, yy = F_norm[idx], y[idx]
            # Forward
            h = z @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2
            g = softmax_grad(logits, yy)
            # Backward
            grad_W2 = h_relu.T @ g + L2 * W2
            grad_b2 = g.sum(axis=0)
            gh = g @ W2.T
            gh[h <= 0] = 0  # ReLU mask
            grad_W1 = z.T @ gh + L2 * W1
            grad_b1 = gh.sum(axis=0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    # Layout: magic, d, D, H, C, feat_mean[D], feat_std[D], cos_basis[8][64], sin_basis[8][64], W1[D][H], b1[H], W2[H][C], b2[C]
    magic = 0x414E4F4D  # 'ANOM'
    d = card["input"]["bytes"]
    out = struct.pack("<5i", magic, d, D, H, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += cos_basis.astype("<f4").tobytes()
    out += sin_basis.astype("<f4").tobytes()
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
    if (nw < 20 || hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (d != 64 || D != 22 || H != 16 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }

    // Expected weight size in bytes
    long expected = 20
        + 4L * D * 2                   // feat_mean, feat_std
        + 4L * 8 * 64 * 2              // cos_basis, sin_basis
        + 4L * (D * H + H + H * C + C); // W1, b1, W2, b2
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *feat_mean = p; p += D;
    const float *feat_std  = p; p += D;
    const float *cos_basis = p; p += 8 * 64;
    const float *sin_basis = p; p += 8 * 64;
    const float *W1 = p; p += D * H;
    const float *b1 = p; p += H;
    const float *W2 = p; p += H * C;
    const float *b2 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * D);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Convert to centered float
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (xi[j] - 127.5f) / 127.5f;

        // Feature extraction (matching train.py order)
        int f = 0;
        float mean = 0, var = 0;
        for (int j = 0; j < 64; j++) mean += xf[j];
        mean /= 64;
        for (int j = 0; j < 64; j++) { float d = xf[j] - mean; var += d * d; }
        var /= 64;
        float std = sqrtf(var) > 0 ? sqrtf(var) : 1.0f;

        feat[f++] = mean;
        feat[f++] = var;

        // skewness
        float m3 = 0;
        for (int j = 0; j < 64; j++) { float d = xf[j] - mean; m3 += d * d * d; }
        m3 /= 64;
        feat[f++] = m3 / (std * std * std);

        // kurtosis (excess)
        float m4 = 0;
        for (int j = 0; j < 64; j++) { float d = xf[j] - mean; m4 += d * d * d * d; }
        m4 /= 64;
        feat[f++] = (var > 0) ? (m4 / (var * var) - 3) : 0;

        float xmin = xf[0], xmax = xf[0];
        for (int j = 1; j < 64; j++) { if (xf[j] < xmin) xmin = xf[j]; if (xf[j] > xmax) xmax = xf[j]; }
        feat[f++] = xmin;
        feat[f++] = xmax;

        // zero crossings
        int zc = 0;
        for (int j = 0; j < 63; j++) if ((xf[j] - mean) * (xf[j+1] - mean) < 0) zc++;
        feat[f++] = (float)zc;

        // autocorrelation lag 1
        float acf_num = 0, acf_den = 0;
        for (int j = 0; j < 63; j++) acf_num += xf[j] * xf[j+1];
        for (int j = 0; j < 64; j++) acf_den += xf[j] * xf[j];
        feat[f++] = (acf_den > 0) ? acf_num / acf_den : 0;

        // first differences
        float d1[63], d1_mean = 0, d1_var = 0, d1_maxabs = 0;
        for (int j = 0; j < 63; j++) { d1[j] = xf[j+1] - xf[j]; d1_mean += d1[j]; }
        d1_mean /= 63;
        for (int j = 0; j < 63; j++) { float d = d1[j] - d1_mean; d1_var += d * d; if (fabsf(d1[j]) > d1_maxabs) d1_maxabs = fabsf(d1[j]); }
        d1_var /= 63;
        feat[f++] = d1_mean; feat[f++] = d1_var; feat[f++] = d1_maxabs;

        // second differences
        float d2[62], d2_mean = 0, d2_var = 0, d2_maxabs = 0;
        for (int j = 0; j < 62; j++) { d2[j] = d1[j+1] - d1[j]; d2_mean += d2[j]; }
        d2_mean /= 62;
        for (int j = 0; j < 62; j++) { float d = d2[j] - d2_mean; d2_var += d * d; if (fabsf(d2[j]) > d2_maxabs) d2_maxabs = fabsf(d2[j]); }
        d2_var /= 62;
        feat[f++] = d2_mean; feat[f++] = d2_var; feat[f++] = d2_maxabs;

        // DFT magnitudes for k=1..8
        for (int kk = 0; kk < 8; kk++) {
            float real = 0, imag = 0;
            const float *cosk = cos_basis + kk * 64;
            const float *sink = sin_basis + kk * 64;
            for (int j = 0; j < 64; j++) { real += xf[j] * cosk[j]; imag += xf[j] * sink[j]; }
            feat[f++] = sqrtf(real*real + imag*imag);
        }

        // Normalize features
        for (int j = 0; j < D; j++) feat[j] = (feat[j] - feat_mean[j]) / feat_std[j];

        // MLP forward: hidden = ReLU(feat * W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int j = 0; j < D; j++) sum += feat[j] * W1[j * H + h];
            hidden[h] = sum > 0 ? sum : 0;
        }
        // Output: logits = hidden * W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[h * C + c];
            logits[c] = sum;
        }
        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```