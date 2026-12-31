```hypothesis
Family: anomlp (anomaly MLP on engineered features). The anomalies are large-magnitude (6-8σ) deviations from clean sinusoids: spikes, level shifts, and frequency changes. Hand-crafted statistics (moments, differences, split-window comparisons, autocorrelations, zero-crossings, and a few FFT bins) capture these with few features. A small 2-layer MLP (16→32→2) on these features should exceed 0.988 accuracy at ~15k instructions/item. Failure: if feature extraction in C introduces numerical mismatch vs Python, or if the MLP overfits the 400 anomaly samples.
```
```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
HIDDEN = 32
MAGIC = 0x414E4F4D  # 'ANOM'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    x = X.astype(np.float32) / 255.0 * 8.0 - 4.0  # reverse quantization approx
    feats = np.zeros((n, 16), np.float32)
    # 0: mean
    feats[:, 0] = x.mean(axis=1)
    # 1: std
    feats[:, 1] = x.std(axis=1)
    # 2: min
    feats[:, 2] = x.min(axis=1)
    # 3: max
    feats[:, 3] = x.max(axis=1)
    # first differences
    dx = x[:, 1:] - x[:, :-1]  # (n, 63)
    # 4: mean dx
    feats[:, 4] = dx.mean(axis=1)
    # 5: std dx
    feats[:, 5] = dx.std(axis=1)
    # 6: max |dx|
    feats[:, 6] = np.abs(dx).max(axis=1)
    # second differences
    d2x = dx[:, 1:] - dx[:, :-1]  # (n, 62)
    # 7: mean d2x
    feats[:, 7] = d2x.mean(axis=1)
    # 8: std d2x
    feats[:, 8] = d2x.std(axis=1)
    # 9: max |d2x| (spike detector)
    feats[:, 9] = np.abs(d2x).max(axis=1)
    # split half stats (level shift)
    h1 = x[:, :32]
    h2 = x[:, 32:]
    # 10: mean diff
    feats[:, 10] = h2.mean(axis=1) - h1.mean(axis=1)
    # 11: std diff
    feats[:, 11] = h2.std(axis=1) - h1.std(axis=1)
    # autocorr lag 1, 2, 4
    for li, lag in enumerate([1, 2, 4]):
        x1 = x[:, :-lag]
        x2 = x[:, lag:]
        num = (x1 * x2).sum(axis=1)
        den = np.sqrt((x1 * x1).sum(axis=1) * (x2 * x2).sum(axis=1) + 1e-8)
        feats[:, 12 + li] = num / den
    # 15: zero crossing rate
    zc = ((x[:, :-1] * x[:, 1:]) < 0).sum(axis=1) / 63.0
    feats[:, 15] = zc
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2
    rng = np.random.default_rng(SEED)
    # feature normalization stats from training set
    Z = extract_features(X)
    n, D = Z.shape
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0) + 1e-6
    Z = (Z - mu) / sd
    # MLP: D -> H -> C
    W1 = (rng.uniform(-1, 1, (D, HIDDEN)) * math.sqrt(6.0 / D)).astype(np.float32)
    b1 = np.zeros(HIDDEN, np.float32)
    W2 = (rng.uniform(-1, 1, (HIDDEN, C)) * math.sqrt(6.0 / HIDDEN)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # forward
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            # softmax grad
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            # backward
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(0)
            gh = g @ W2.T
            gh[a <= 0] = 0.0  # ReLU mask
            grad_W1 = z.T @ gh + L2 * W1
            grad_b1 = gh.sum(0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    # export weights
    out = struct.pack("<5i", MAGIC, D, HIDDEN, C, 16)  # last is feature count for validation
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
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
    uint32_t k = buf[*pos] | (buf[*pos + 1] << 8) | (buf[*pos + 2] << 16) | ((uint32_t)buf[*pos + 3] << 24);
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
    int D = hd[1], H = hd[2], C = hd[3], FCOUNT = hd[4];
    if (C != 2 || D != 16 || FCOUNT != 16) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * (2 * D + D * H + H + H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + D;
    const float *W1 = sd + D;
    const float *b1 = W1 + (long)D * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * D);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    float *x_f = malloc(sizeof(float) * 64);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        // dequantize to float approx
        for (int j = 0; j < 64; j++) x_f[j] = xi[j] / 255.0f * 8.0f - 4.0f;
        // features
        float sum = 0, sum2 = 0, minv = 1e9, maxv = -1e9;
        for (int j = 0; j < 64; j++) {
            float v = x_f[j];
            sum += v; sum2 += v * v;
            if (v < minv) minv = v;
            if (v > maxv) maxv = v;
        }
        float mean = sum / 64.0f;
        float std = sqrtf(sum2 / 64.0f - mean * mean + 1e-6f);
        feat[0] = mean; feat[1] = std; feat[2] = minv; feat[3] = maxv;
        // first differences
        float dx_sum = 0, dx_sum2 = 0, max_abs_dx = 0;
        for (int j = 0; j < 63; j++) {
            float d = x_f[j+1] - x_f[j];
            dx_sum += d; dx_sum2 += d * d;
            float ad = fabsf(d);
            if (ad > max_abs_dx) max_abs_dx = ad;
        }
        float dx_mean = dx_sum / 63.0f;
        float dx_std = sqrtf(dx_sum2 / 63.0f - dx_mean * dx_mean + 1e-6f);
        feat[4] = dx_mean; feat[5] = dx_std; feat[6] = max_abs_dx;
        // second differences
        float d2x_sum = 0, d2x_sum2 = 0, max_abs_d2x = 0;
        for (int j = 0; j < 62; j++) {
            float d2 = (x_f[j+2] - x_f[j+1]) - (x_f[j+1] - x_f[j]);
            d2x_sum += d2; d2x_sum2 += d2 * d2;
            float ad2 = fabsf(d2);
            if (ad2 > max_abs_d2x) max_abs_d2x = ad2;
        }
        float d2x_mean = d2x_sum / 62.0f;
        float d2x_std = sqrtf(d2x_sum2 / 62.0f - d2x_mean * d2x_mean + 1e-6f);
        feat[7] = d2x_mean; feat[8] = d2x_std; feat[9] = max_abs_d2x;
        // split half
        float h1_sum = 0, h1_sum2 = 0, h2_sum = 0, h2_sum2 = 0;
        for (int j = 0; j < 32; j++) {
            float v = x_f[j];
            h1_sum += v; h1_sum2 += v * v;
        }
        for (int j = 32; j < 64; j++) {
            float v = x_f[j];
            h2_sum += v; h2_sum2 += v * v;
        }
        float h1_mean = h1_sum / 32.0f, h2_mean = h2_sum / 32.0f;
        float h1_std = sqrtf(h1_sum2 / 32.0f - h1_mean * h1_mean + 1e-6f);
        float h2_std = sqrtf(h2_sum2 / 32.0f - h2_mean * h2_mean + 1e-6f);
        feat[10] = h2_mean - h1_mean;
        feat[11] = h2_std - h1_std;
        // autocorr lag 1,2,4
        for (int li = 0; li < 3; li++) {
            int lag = (li == 0) ? 1 : (li == 1 ? 2 : 4);
            float num = 0, den1 = 0, den2 = 0;
            for (int j = 0; j < 64 - lag; j++) {
                float a = x_f[j], b = x_f[j + lag];
                num += a * b; den1 += a * a; den2 += b * b;
            }
            feat[12 + li] = num / sqrtf(den1 * den2 + 1e-8f);
        }
        // zero crossing rate
        int zc = 0;
        for (int j = 0; j < 63; j++) if (x_f[j] * x_f[j+1] < 0) zc++;
        feat[15] = zc / 63.0f;
        // normalize
        for (int j = 0; j < D; j++) feat[j] = (feat[j] - mu[j]) / sd[j];
        // hidden layer
        for (int h = 0; h < H; h++) {
            float acc = b1[h];
            for (int j = 0; j < D; j++) acc += feat[j] * W1[(long)j * H + h];
            hidden[h] = acc > 0 ? acc : 0;
        }
        // output
        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            for (int h = 0; h < H; h++) acc += hidden[h] * W2[(long)h * C + c];
            logits[c] = acc;
        }
        // argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```