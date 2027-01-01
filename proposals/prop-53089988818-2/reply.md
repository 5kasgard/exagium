```hypothesis
The anomaly windows are quantized noisy sinusoids where anomalies (spike, level shift, frequency change) create distinct time-domain signatures. A small set of handcrafted features (mean, variance, max 1st/2nd differences, autocorrelation, zero-crossings, high-frequency energy) captures these perturbations efficiently. A tiny MLP (10→16→2) on these features should exceed linear per-byte accuracy with far fewer operations. If dev accuracy falls below 0.97, the feature set is insufficient.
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
HIDDEN = 16

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X_bytes):
    # X_bytes: (n, 64) uint8
    n = X_bytes.shape[0]
    feats = np.zeros((n, 10), dtype=np.float32)
    x = X_bytes.astype(np.float32)
    # 1. mean
    feats[:,0] = x.mean(axis=1)
    # 2. variance
    feats[:,1] = x.var(axis=1)
    # 3. max abs first difference
    diff1 = np.abs(np.diff(x, axis=1))
    feats[:,2] = diff1.max(axis=1)
    # 4. max abs second difference
    diff2 = np.abs(x[:,2:] - 2*x[:,1:-1] + x[:,:-2])
    feats[:,3] = diff2.max(axis=1)
    # 5. autocorrelation at lag 1
    x_shift = x[:,:-1]
    x_shift1 = x[:,1:]
    num = (x_shift * x_shift1).sum(axis=1)
    den = (x_shift * x_shift).sum(axis=1) + 1e-8
    feats[:,4] = num / den
    # 6. zero-crossing rate (relative to mean)
    x_centered = x - feats[:,0:1]
    signs = np.sign(x_centered)
    zero_cross = ((signs[:,:-1] * signs[:,1:]) < 0).sum(axis=1)
    feats[:,5] = zero_cross.astype(np.float32)
    # 7. high-frequency energy (sum of squared second differences)
    feats[:,6] = (diff2 * diff2).sum(axis=1)
    # 8. total variation (sum of abs first differences)
    feats[:,7] = diff1.sum(axis=1)
    # 9. max value
    feats[:,8] = x.max(axis=1)
    # 10. min value
    feats[:,9] = x.min(axis=1)
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]

    # Feature extraction
    Z = extract_features(X_bytes)
    d = Z.shape[1]

    rng = np.random.default_rng(SEED)
    # He initialization for ReLU
    W1 = (rng.normal(0, math.sqrt(2.0/d), (d, HIDDEN))).astype(np.float32)
    b1 = np.zeros(HIDDEN, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0/HIDDEN), (HIDDEN, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z, yy = Z[idx], y[idx]
            # Forward
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            # Softmax gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = probs / len(yy)  # (batch, C)
            # Backprop
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(axis=0)
            gh = g @ W2.T
            gh[a <= 0] = 0  # ReLU mask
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

    # Write weights.bin: magic, version, d, H, C, then W1, b1, W2, b2 (all float32 little-endian)
    magic = 0x414E4F4D  # 'ANOM'
    version = 1
    out = struct.pack("<4i", magic, version, d, HIDDEN, C)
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
    float sum = 0.0f, sum2 = 0.0f;
    for (int i = 0; i < 64; i++) {
        float v = (float)x[i];
        sum += v;
        sum2 += v * v;
    }
    float mean = sum / 64.0f;
    feat[0] = mean;
    feat[1] = sum2 / 64.0f - mean * mean;

    float max_diff1 = 0.0f, max_diff2 = 0.0f;
    float autocorr_num = 0.0f, autocorr_den = 0.0f;
    float zero_cross = 0.0f;
    float hf_energy = 0.0f;
    float total_var = 0.0f;
    float max_val = -1e9f, min_val = 1e9f;

    for (int i = 0; i < 64; i++) {
        float v = (float)x[i];
        if (v > max_val) max_val = v;
        if (v < min_val) min_val = v;
    }

    for (int i = 0; i < 63; i++) {
        float d1 = (float)x[i+1] - (float)x[i];
        float ad1 = fabsf(d1);
        if (ad1 > max_diff1) max_diff1 = ad1;
        total_var += ad1;
        autocorr_num += (float)x[i] * (float)x[i+1];
        autocorr_den += (float)x[i] * (float)x[i];
        float c1 = (float)x[i] - mean;
        float c2 = (float)x[i+1] - mean;
        if (c1 * c2 < 0) zero_cross += 1.0f;
    }
    autocorr_den += (float)x[63] * (float)x[63];
    feat[2] = max_diff1;

    for (int i = 0; i < 62; i++) {
        float d2 = (float)x[i+2] - 2.0f*(float)x[i+1] + (float)x[i];
        float ad2 = fabsf(d2);
        if (ad2 > max_diff2) max_diff2 = ad2;
        hf_energy += d2 * d2;
    }
    feat[3] = max_diff2;
    feat[4] = (autocorr_den > 0) ? autocorr_num / autocorr_den : 0.0f;
    feat[5] = zero_cross;
    feat[6] = hf_energy;
    feat[7] = total_var;
    feat[8] = max_val;
    feat[9] = min_val;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x414E4F4D || hd[1] != 1) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[2], H = hd[3], C = hd[4];
    if (d != 10 || C != 2 || H <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20 + 4L * (d * H + H + H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W1 = (const float *)(hd + 5);
    const float *b1 = W1 + d * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(d * sizeof(float));
    float *hidden = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        // hidden = ReLU(feat @ W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int j = 0; j < d; j++) sum += feat[j] * W1[j * H + h];
            hidden[h] = sum > 0 ? sum : 0;
        }
        // logits = hidden @ W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[h * C + c];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```