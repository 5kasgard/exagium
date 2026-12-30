```hypothesis
Family: anomfeat-mlp (handcrafted features + tiny MLP). The 64-sample windows are quantized noisy sinusoids; anomalies (spike, level shift, frequency change) break the sinusoid's spectral/temporal regularity. Eight scalar features (mean, std, autocorr@1, autocorr@2, high-frequency ratio, max, min, max|dev|) capture these disturbances with near-zero redundancy. A 8→16→2 MLP on normalized features should exceed linear accuracy (0.9695) at ~1/50th the inference cost (≈1k FLOPs vs 50k). Failure: dev accuracy ≤0.970 or instructions/item >5000.
```
```python
import json, math, struct, sys
import numpy as np

HIDDEN = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X):
    """X: (n, 64) uint8 -> (n, 8) float32 features"""
    n = X.shape[0]
    # Convert to float roughly in [-4, 4] per quantization (x+4)/8*255
    x = (X.astype(np.float32) - 127.5) * (8.0 / 255.0)  # approx [-4,4]
    feats = np.zeros((n, 8), np.float32)
    # 0: mean
    feats[:, 0] = x.mean(axis=1)
    # 1: std
    feats[:, 1] = x.std(axis=1)
    # 2: autocorr lag 1
    x1 = x[:, :-1]; x2 = x[:, 1:]
    num = (x1 * x2).sum(axis=1)
    den = (x * x).sum(axis=1) + 1e-8
    feats[:, 2] = num / den
    # 3: autocorr lag 2
    x1 = x[:, :-2]; x2 = x[:, 2:]
    num = (x1 * x2).sum(axis=1)
    feats[:, 3] = num / den
    # 4: high-frequency energy ratio (sum of squared differences / total power)
    diff = x[:, 1:] - x[:, :-1]
    hf = (diff * diff).sum(axis=1)
    feats[:, 4] = hf / den
    # 5: max
    feats[:, 5] = x.max(axis=1)
    # 6: min
    feats[:, 6] = x.min(axis=1)
    # 7: max absolute deviation from mean
    feats[:, 7] = np.abs(x - feats[:, 0:1]).max(axis=1)
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2
    n = X.shape[0]
    # Extract features
    F = extract_features(X)  # (n, 8)
    # Normalize features on training set
    f_mean = F.mean(axis=0).astype(np.float32)
    f_std = F.std(axis=0).astype(np.float32)
    f_std[f_std == 0] = 1.0
    Z = ((F - f_mean) / f_std).astype(np.float32)  # (n, 8)
    k = 8
    rng = np.random.default_rng(SEED)
    # Init MLP: 8 -> 16 -> 2
    W1 = (rng.uniform(-1, 1, (k, HIDDEN)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(HIDDEN, np.float32)
    W2 = (rng.uniform(-1, 1, (HIDDEN, C)) * math.sqrt(6.0 / HIDDEN)).astype(np.float32)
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
            logits = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)  # (B, C)
            # Backprop
            gh = g @ W2.T  # (B, H)
            gh *= (a > 0).astype(np.float32)  # ReLU mask
            grads = [
                z.T @ gh + L2 * W1,      # W1
                gh.sum(axis=0),           # b1
                h.T @ g + L2 * W2,        # W2
                g.sum(axis=0)             # b2
            ]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    # Pack weights: magic, n_features, hidden, n_classes, f_mean[8], f_std[8], W1, b1, W2, b2
    magic = 0x414E4F4D  # "ANOM"
    out = struct.pack("<4i", magic, k, HIDDEN, C)
    out += f_mean.tobytes() + f_std.tobytes()
    out += W1.tobytes() + b1.tobytes() + W2.tobytes() + b2.tobytes()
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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int k = hd[1], H = hd[2], C = hd[3];
    if (k != 8 || H != 16 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 16 + 8*4 + 8*4 + 8*16*4 + 16*4 + 16*2*4 + 2*4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }
    const float *ptr = (const float *)(hd + 4);
    const float *f_mean = ptr; ptr += 8;
    const float *f_std = ptr; ptr += 8;
    const float *W1 = ptr; ptr += 8*16;
    const float *b1 = ptr; ptr += 16;
    const float *W2 = ptr; ptr += 16*2;
    const float *b2 = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float hidden[16], logits[2];
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if (len != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, len); return 3; }
        // Convert to float [-4,4] and compute 8 features
        float sum = 0, sum2 = 0, sum_ac1 = 0, sum_ac2 = 0, sum_hf = 0;
        float maxv = -1e9, minv = 1e9;
        float xf[64];
        for (int j = 0; j < 64; j++) {
            float v = (xi[j] - 127.5f) * (8.0f / 255.0f);
            xf[j] = v;
            sum += v;
            sum2 += v * v;
            if (v > maxv) maxv = v;
            if (v < minv) minv = v;
        }
        float mean = sum / 64.0f;
        for (int j = 0; j < 63; j++) sum_ac1 += xf[j] * xf[j+1];
        for (int j = 0; j < 62; j++) sum_ac2 += xf[j] * xf[j+2];
        for (int j = 0; j < 63; j++) { float d = xf[j+1] - xf[j]; sum_hf += d * d; }
        float den = sum2 + 1e-8f;
        float ac1 = sum_ac1 / den;
        float ac2 = sum_ac2 / den;
        float hf_ratio = sum_hf / den;
        float max_dev = 0;
        for (int j = 0; j < 64; j++) {
            float d = fabsf(xf[j] - mean);
            if (d > max_dev) max_dev = d;
        }
        float feats[8] = {mean, sqrtf(sum2/64.0f - mean*mean + 1e-8f), ac1, ac2, hf_ratio, maxv, minv, max_dev};
        // Normalize
        for (int j = 0; j < 8; j++) feats[j] = (feats[j] - f_mean[j]) / f_std[j];
        // MLP forward: 8 -> 16 ReLU -> 2
        for (int h = 0; h < 16; h++) {
            float acc = b1[h];
            for (int j = 0; j < 8; j++) acc += feats[j] * W1[j*16 + h];
            hidden[h] = acc > 0 ? acc : 0;
        }
        for (int c = 0; c < 2; c++) {
            float acc = b2[c];
            for (int h = 0; h < 16; h++) acc += hidden[h] * W2[h*2 + c];
            logits[c] = acc;
        }
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```