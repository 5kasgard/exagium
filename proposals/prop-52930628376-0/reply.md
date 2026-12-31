```hypothesis
Family: label-temporal (window-level temporal statistics + small MLP).
Why: The anomaly types (spike, level shift, frequency change) create distinct signatures in temporal derivatives and autocorrelation of the 64-sample sinusoid. Label-linear uses only per-position z-scored bytes, ignoring temporal structure. This model computes 15 handcrafted features (mean, std, min, max, range, 1st/2nd diff stats, autocorr lags 1-2, zero-crossing rate, diff2 energy) per window, normalizes them, and classifies with a 15→16→2 MLP. It should achieve higher accuracy on the dev split. Failure would show these features are insufficient or the MLP overfits the 10% anomaly rate.
```
```python
import json, math, struct, sys
import numpy as np

HIDDEN = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
NUM_FEATURES = 15
MAGIC = 0x54454D50

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):
    n = X.shape[0]
    Xf = X.astype(np.float32)
    feats = np.zeros((n, NUM_FEATURES), dtype=np.float32)
    for i in range(n):
        x = Xf[i]
        feats[i, 0] = x.mean()
        feats[i, 1] = x.std()
        feats[i, 2] = x.min()
        feats[i, 3] = x.max()
        feats[i, 4] = feats[i, 3] - feats[i, 2]
        diff1 = x[1:] - x[:-1]
        feats[i, 5] = diff1.mean()
        feats[i, 6] = diff1.std()
        feats[i, 7] = np.abs(diff1).max()
        diff2 = diff1[1:] - diff1[:-1]
        feats[i, 8] = diff2.mean()
        feats[i, 9] = diff2.std()
        feats[i, 10] = np.abs(diff2).max()
        denom = np.dot(x, x) + 1e-6
        feats[i, 11] = np.dot(x[:-1], x[1:]) / denom
        feats[i, 12] = np.dot(x[:-2], x[2:]) / denom
        signs = np.sign(diff1)
        zc = np.sum(signs[1:] != signs[:-1])
        feats[i, 13] = zc / 62.0
        feats[i, 14] = np.mean(diff2 * diff2)
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2
    n = X_bytes.shape[0]
    
    Z = compute_features(X_bytes)
    rng = np.random.default_rng(SEED)
    feat_mean = Z.mean(axis=0).astype(np.float32)
    feat_std = Z.std(axis=0).astype(np.float32)
    feat_std[feat_std == 0] = 1.0
    Z_norm = (Z - feat_mean) / feat_std
    
    k = NUM_FEATURES
    W1 = (rng.uniform(-1, 1, (k, HIDDEN)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(HIDDEN, np.float32)
    W2 = (rng.uniform(-1, 1, (HIDDEN, C)) * math.sqrt(6.0 / HIDDEN)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    
    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_norm[idx], y[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            logits = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(0)
            gh = g @ W2.T
            gh *= (a > 0).astype(np.float32)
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
    
    out = struct.pack("<4i", MAGIC, NUM_FEATURES, HIDDEN, C)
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
    if (nw < 16 || hd[0] != 0x54454D50) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int num_features = hd[1], hidden = hd[2], classes = hd[3];
    if (num_features != 15 || hidden != 16 || classes != 2) {
        fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (num_features + num_features + num_features * hidden + hidden + hidden * classes + classes);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }
    
    const float *feat_mean = (const float *)(hd + 4);
    const float *feat_std = feat_mean + num_features;
    const float *W1 = feat_std + num_features;
    const float *b1 = W1 + num_features * hidden;
    const float *W2 = b1 + hidden;
    const float *b2 = W2 + hidden * classes;
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float features[15];
    float diff1[63];
    float diff2[62];
    float hidden_act[16];
    float logits[2];
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];
        
        float sum = 0, sum_sq = 0;
        float min_v = 255, max_v = 0;
        for (int j = 0; j < 64; j++) {
            float v = xf[j];
            sum += v; sum_sq += v * v;
            if (v < min_v) min_v = v;
            if (v > max_v) max_v = v;
        }
        float mean = sum / 64.0f;
        features[0] = mean;
        features[1] = sqrtf(fmaxf(0.0f, sum_sq / 64.0f - mean * mean));
        features[2] = min_v;
        features[3] = max_v;
        features[4] = max_v - min_v;
        
        for (int j = 0; j < 63; j++) diff1[j] = xf[j+1] - xf[j];
        float sum_d1 = 0, sum_d1_sq = 0, max_abs_d1 = 0;
        for (int j = 0; j < 63; j++) {
            float v = diff1[j];
            sum_d1 += v; sum_d1_sq += v * v;
            float av = fabsf(v); if (av > max_abs_d1) max_abs_d1 = av;
        }
        float mean_d1 = sum_d1 / 63.0f;
        features[5] = mean_d1;
        features[6] = sqrtf(fmaxf(0.0f, sum_d1_sq / 63.0f - mean_d1 * mean_d1));
        features[7] = max_abs_d1;
        
        for (int j = 0; j < 62; j++) diff2[j] = diff1[j+1] - diff1[j];
        float sum_d2 = 0, sum_d2_sq = 0, max_abs_d2 = 0;
        for (int j = 0; j < 62; j++) {
            float v = diff2[j];
            sum_d2 += v; sum_d2_sq += v * v;
            float av = fabsf(v); if (av > max_abs_d2) max_abs_d2 = av;
        }
        float mean_d2 = sum_d2 / 62.0f;
        features[8] = mean_d2;
        features[9] = sqrtf(fmaxf(0.0f, sum_d2_sq / 62.0f - mean_d2 * mean_d2));
        features[10] = max_abs_d2;
        
        float num1 = 0, denom = sum_sq + 1e-6f;
        for (int j = 0; j < 63; j++) num1 += xf[j] * xf[j+1];
        features[11] = num1 / denom;
        float num2 = 0;
        for (int j = 0; j < 62; j++) num2 += xf[j] * xf[j+2];
        features[12] = num2 / denom;
        
        int zc = 0;
        for (int j = 0; j < 62; j++) {
            float a = diff1[j], b = diff1[j+1];
            if ((a > 0 && b < 0) || (a < 0 && b > 0)) zc++;
        }
        features[13] = (float)zc / 62.0f;
        features[14] = sum_d2_sq / 62.0f;
        
        for (int f = 0; f < 15; f++) features[f] = (features[f] - feat_mean[f]) / feat_std[f];
        
        for (int h = 0; h < 16; h++) {
            float acc = b1[h];
            for (int f = 0; f < 15; f++) acc += features[f] * W1[f * 16 + h];
            hidden_act[h] = acc > 0 ? acc : 0.0f;
        }
        
        for (int c = 0; c < 2; c++) {
            float acc = b2[c];
            for (int h = 0; h < 16; h++) acc += hidden_act[h] * W2[h * 2 + c];
            logits[c] = acc;
        }
        
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```