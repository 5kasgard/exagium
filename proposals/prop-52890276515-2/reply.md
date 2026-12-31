```hypothesis
Family: tsfeat-mlp (time-series feature MLP). The 64-sample quantized sinusoids have three anomaly types (spike, level shift, frequency change) that produce distinct signatures in simple time/frequency features. A hand-crafted feature extractor (16 features: moments, differences, autocorrelations, energy ratio) followed by a tiny 16→16→2 MLP targets these signatures directly, avoiding the overhead of generic CNNs. It should exceed 0.988 accuracy at ~2k instructions/item. Failure: if feature set misses the frequency-change signature, accuracy stays ≤0.98.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR, L2, BATCH = 3e-3, 1e-4, 64
MAX_EPOCHS, SAMPLES = 100, 600000
H = 16
MAGIC = 0x5453464D  # "TSFM"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X_bytes):
    """X_bytes: (n, 64) uint8 -> (n, 16) float32 features"""
    n = X_bytes.shape[0]
    # Convert to float: (x+4)/8*255 rounded -> x = byte*8/255 - 4
    scale = 8.0 / 255.0
    X = X_bytes.astype(np.float32) * scale - 4.0  # (n, 64)
    F = np.empty((n, 16), np.float32)

    # 0: mean, 1: std, 2: min, 3: max
    F[:, 0] = X.mean(axis=1)
    F[:, 1] = X.std(axis=1)
    F[:, 2] = X.min(axis=1)
    F[:, 3] = X.max(axis=1)

    # 4: median (approximate via partition)
    F[:, 4] = np.partition(X, 32, axis=1)[:, 32]

    # First differences
    diff = X[:, 1:] - X[:, :-1]  # (n, 63)
    F[:, 5] = diff.mean(axis=1)
    F[:, 6] = diff.std(axis=1)
    F[:, 7] = np.abs(diff).max(axis=1)

    # Second differences
    diff2 = X[:, 2:] - 2*X[:, 1:-1] + X[:, :-2]  # (n, 62)
    F[:, 8] = diff2.mean(axis=1)
    F[:, 9] = diff2.std(axis=1)
    F[:, 10] = np.abs(diff2).max(axis=1)

    # Autocorrelations at lags 1,2,4,8
    for idx, lag in enumerate([1, 2, 4, 8]):
        x1 = X[:, :-lag]
        x2 = X[:, lag:]
        mu1 = x1.mean(axis=1, keepdims=True)
        mu2 = x2.mean(axis=1, keepdims=True)
        std1 = x1.std(axis=1, keepdims=True) + 1e-8
        std2 = x2.std(axis=1, keepdims=True) + 1e-8
        corr = ((x1 - mu1) * (x2 - mu2)).mean(axis=1) / (std1 * std2).squeeze()
        F[:, 11 + idx] = corr

    # 15: energy ratio (second half / first half)
    e1 = (X[:, :32] ** 2).sum(axis=1)
    e2 = (X[:, 32:] ** 2).sum(axis=1)
    F[:, 15] = e2 / (e1 + 1e-8)

    return F

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    # Extract features
    F = extract_features(X_bytes)  # (n, 16)
    n, d = F.shape
    assert d == 16

    # Standardize features using training statistics
    mean = F.mean(axis=0).astype(np.float32)
    std = F.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Z = ((F - mean) / std).astype(np.float32)

    rng = np.random.default_rng(SEED)
    # MLP: 16 -> H (ReLU) -> 2
    W1 = (rng.uniform(-1, 1, (d, H)) * math.sqrt(6.0 / d)).astype(np.float32)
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
            # Forward
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            # Backward
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(axis=0)
            gh = g @ W2.T
            gh[a <= 0] = 0.0  # ReLU mask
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

    # Pack weights: magic, F, H, C, mean[16], std[16], W1[16*H], b1[H], W2[H*2], b2[2]
    out = struct.pack("<4I", MAGIC, d, H, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x5453464D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (F != 16 || C != 2 || H != 16) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16 + 4L * (F + F + F*H + H + H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std  = mean + F;
    const float *W1   = std  + F;
    const float *b1   = W1   + (long)F * H;
    const float *W2   = b1   + H;
    const float *b2   = W2   + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16], hidden[16], logits[2];
    const float scale = 8.0f / 255.0f;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Convert to float in registers
        float X[64];
        for (int j = 0; j < 64; j++) X[j] = xi[j] * scale - 4.0f;

        // --- Feature extraction (matches Python) ---
        // 0: mean, 1: std, 2: min, 3: max
        float sum = 0, sumsq = 0, vmin = X[0], vmax = X[0];
        for (int j = 0; j < 64; j++) {
            float v = X[j];
            sum += v; sumsq += v*v;
            if (v < vmin) vmin = v;
            if (v > vmax) vmax = v;
        }
        float mu = sum / 64.0f;
        float sigma = sqrtf(sumsq / 64.0f - mu*mu);
        feat[0] = mu; feat[1] = sigma; feat[2] = vmin; feat[3] = vmax;

        // 4: median (nth_element via simple sort of 64 elements - small enough)
        float sorted[64];
        memcpy(sorted, X, 64*sizeof(float));
        for (int a = 1; a < 64; a++) {
            float key = sorted[a]; int b = a - 1;
            while (b >= 0 && sorted[b] > key) { sorted[b+1] = sorted[b]; b--; }
            sorted[b+1] = key;
        }
        feat[4] = sorted[32];

        // First differences (63)
        float dsum = 0, dsumsq = 0, dmaxabs = 0;
        float diff[63];
        for (int j = 0; j < 63; j++) {
            float d = X[j+1] - X[j];
            diff[j] = d;
            dsum += d; dsumsq += d*d;
            float ad = fabsf(d); if (ad > dmaxabs) dmaxabs = ad;
        }
        float dmu = dsum / 63.0f;
        float dsigma = sqrtf(dsumsq / 63.0f - dmu*dmu);
        feat[5] = dmu; feat[6] = dsigma; feat[7] = dmaxabs;

        // Second differences (62)
        float d2sum = 0, d2sumsq = 0, d2maxabs = 0;
        for (int j = 0; j < 62; j++) {
            float d2 = X[j+2] - 2*X[j+1] + X[j];
            d2sum += d2; d2sumsq += d2*d2;
            float ad2 = fabsf(d2); if (ad2 > d2maxabs) d2maxabs = ad2;
        }
        float d2mu = d2sum / 62.0f;
        float d2sigma = sqrtf(d2sumsq / 62.0f - d2mu*d2mu);
        feat[8] = d2mu; feat[9] = d2sigma; feat[10] = d2maxabs;

        // Autocorrelations at lags 1,2,4,8
        int lags[4] = {1, 2, 4, 8};
        for (int li = 0; li < 4; li++) {
            int lag = lags[li];
            int nseg = 64 - lag;
            float sum1 = 0, sum2 = 0, sum12 = 0, sum1sq = 0, sum2sq = 0;
            for (int j = 0; j < nseg; j++) {
                float a = X[j], b = X[j+lag];
                sum1 += a; sum2 += b; sum12 += a*b; sum1sq += a*a; sum2sq += b*b;
            }
            float mu1 = sum1 / nseg, mu2 = sum2 / nseg;
            float cov = sum12 / nseg - mu1*mu2;
            float var1 = sum1sq / nseg - mu1*mu1;
            float var2 = sum2sq / nseg - mu2*mu2;
            feat[11+li] = cov / (sqrtf(var1*var2) + 1e-8f);
        }

        // 15: energy ratio second half / first half
        float e1 = 0, e2 = 0;
        for (int j = 0; j < 32; j++) e1 += X[j]*X[j];
        for (int j = 32; j < 64; j++) e2 += X[j]*X[j];
        feat[15] = e2 / (e1 + 1e-8f);

        // --- Standardize ---
        for (int j = 0; j < 16; j++) feat[j] = (feat[j] - mean[j]) / std[j];

        // --- MLP forward: 16 -> 16 (ReLU) -> 2 ---
        for (int h = 0; h < H; h++) {
            float acc = b1[h];
            for (int j = 0; j < 16; j++) acc += feat[j] * W1[(long)j * H + h];
            hidden[h] = acc > 0 ? acc : 0;
        }
        for (int c = 0; c < 2; c++) {
            float acc = b2[c];
            for (int h = 0; h < H; h++) acc += hidden[h] * W2[(long)h * 2 + c];
            logits[c] = acc;
        }
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```