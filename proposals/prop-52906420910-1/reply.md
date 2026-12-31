```hypothesis
Family: specfeat — fixed-size spectral/temporal features + tiny MLP. The data are quantized noisy sinusoids; anomalies (spike, level shift, frequency change) manifest as distinct deviations in autocorrelation, difference statistics, and low-frequency power. A 20-feature vector (mean, std, diff stats, autocorr at lags 1–8, zero-crossings, range) fed to a 16-unit ReLU MLP should capture these patterns more efficiently than raw-byte models. If dev accuracy ≤ 0.9695 (label-linear) or inference cost ≥ 50k insn/item, the hypothesis fails.
```
```python
"""specfeat: spectral/temporal features + 1-hidden-layer MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, struct, sys
import numpy as np

SEED = 1
HIDDEN = 16
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
MAGIC = 0x53504543  # 'SPEC'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(x):  # x: (64,) uint8
    x = x.astype(np.float32)
    feats = []
    feats.append(x.mean())
    feats.append(x.std() + 1e-8)
    
    d1 = np.diff(x)
    feats.append(d1.mean())
    feats.append(d1.std() + 1e-8)
    feats.append(np.abs(d1).max())
    feats.append(d1.min())
    feats.append(d1.max())
    
    d2 = np.diff(d1)
    feats.append(d2.mean())
    feats.append(d2.std() + 1e-8)
    feats.append(np.abs(d2).max())
    
    xc = x - x.mean()
    var = np.dot(xc, xc) + 1e-8
    for lag in range(1, 9):
        if lag < len(x):
            ac = np.dot(xc[:-lag], xc[lag:]) / var
            feats.append(ac)
        else:
            feats.append(0.0)
    
    zc = ((xc[:-1] * xc[1:]) < 0).sum() / (len(x) - 1)
    feats.append(zc)
    
    feats.append(x.max() - x.min())
    
    return np.array(feats, dtype=np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]
    
    # Compute features
    F_list = [compute_features(X_bytes[i]) for i in range(n)]
    X = np.stack(F_list)  # (n, 20)
    n, F = X.shape
    
    # Normalize features
    rng = np.random.default_rng(SEED)
    feat_mean = X.mean(axis=0)
    feat_std = X.std(axis=0) + 1e-8
    X_norm = (X - feat_mean) / feat_std
    
    # Initialize weights
    W1 = (rng.uniform(-1, 1, (F, HIDDEN)) * np.sqrt(6.0 / F)).astype(np.float32)
    b1 = np.zeros(HIDDEN, np.float32)
    W2 = (rng.uniform(-1, 1, (HIDDEN, C)) * np.sqrt(6.0 / HIDDEN)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    
    def softmax_grad(logits, y_idx):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_idx)), y_idx] -= 1.0
        return (probs / len(y_idx)).astype(np.float32)
    
    for _ in range(min(MAX_EPOCHS, int(np.ceil(SAMPLES / n)))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X_norm[idx]
            yb = y[idx]
            
            # Forward
            h = xb @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2
            
            # Gradient
            g = softmax_grad(logits, yb)
            gh = g @ W2.T
            gh[h <= 0] = 0
            
            grad_W2 = h_relu.T @ g + L2 * W2
            grad_b2 = g.sum(axis=0)
            grad_W1 = xb.T @ gh + L2 * W1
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
    
    # Write weights
    out = struct.pack("<4i", MAGIC, F, HIDDEN, C)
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
/* specfeat: spectral/temporal features + 1-hidden-layer MLP for anomaly detection.
 * ./infer weights.bin in.rec N
 * Weights format: magic(0x53504543), n_features, hidden, classes,
 *   feature_mean[n_features], feature_std[n_features],
 *   W1[n_features][hidden], b1[hidden], W2[hidden][classes], b2[classes] */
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
    
    int idx = 0;
    float sum = 0.0f;
    for (int i = 0; i < 64; i++) sum += xf[i];
    float mean = sum / 64.0f;
    feat[idx++] = mean;
    
    float var = 0.0f;
    for (int i = 0; i < 64; i++) { float d = xf[i] - mean; var += d * d; }
    feat[idx++] = sqrtf(var / 64.0f) + 1e-8f;
    
    float d1[63];
    for (int i = 0; i < 63; i++) d1[i] = xf[i+1] - xf[i];
    
    float sum_d1 = 0.0f;
    for (int i = 0; i < 63; i++) sum_d1 += d1[i];
    feat[idx++] = sum_d1 / 63.0f;
    
    float var_d1 = 0.0f;
    for (int i = 0; i < 63; i++) { float d = d1[i] - feat[idx-1]; var_d1 += d * d; }
    feat[idx++] = sqrtf(var_d1 / 63.0f) + 1e-8f;
    
    float max_abs_d1 = 0.0f, min_d1 = d1[0], max_d1 = d1[0];
    for (int i = 0; i < 63; i++) {
        float ad = fabsf(d1[i]);
        if (ad > max_abs_d1) max_abs_d1 = ad;
        if (d1[i] < min_d1) min_d1 = d1[i];
        if (d1[i] > max_d1) max_d1 = d1[i];
    }
    feat[idx++] = max_abs_d1;
    feat[idx++] = min_d1;
    feat[idx++] = max_d1;
    
    float d2[62];
    for (int i = 0; i < 62; i++) d2[i] = d1[i+1] - d1[i];
    
    float sum_d2 = 0.0f;
    for (int i = 0; i < 62; i++) sum_d2 += d2[i];
    feat[idx++] = sum_d2 / 62.0f;
    
    float var_d2 = 0.0f;
    for (int i = 0; i < 62; i++) { float d = d2[i] - feat[idx-1]; var_d2 += d * d; }
    feat[idx++] = sqrtf(var_d2 / 62.0f) + 1e-8f;
    
    float max_abs_d2 = 0.0f;
    for (int i = 0; i < 62; i++) { float ad = fabsf(d2[i]); if (ad > max_abs_d2) max_abs_d2 = ad; }
    feat[idx++] = max_abs_d2;
    
    float xc[64];
    for (int i = 0; i < 64; i++) xc[i] = xf[i] - mean;
    float var_x = 0.0f;
    for (int i = 0; i < 64; i++) var_x += xc[i] * xc[i];
    var_x += 1e-8f;
    
    for (int lag = 1; lag <= 8; lag++) {
        float ac = 0.0f;
        for (int i = 0; i < 64 - lag; i++) ac += xc[i] * xc[i + lag];
        feat[idx++] = ac / var_x;
    }
    
    int zc = 0;
    for (int i = 0; i < 63; i++) if (xc[i] * xc[i+1] < 0.0f) zc++;
    feat[idx++] = (float)zc / 63.0f;
    
    float min_x = xf[0], max_x = xf[0];
    for (int i = 1; i < 64; i++) {
        if (xf[i] < min_x) min_x = xf[i];
        if (xf[i] > max_x) max_x = xf[i];
    }
    feat[idx++] = max_x - min_x;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x53504543) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (C < 1 || C > 256 || F != 20 || H != 16) { fprintf(stderr, "bad weights dims\n"); return 3; }
    
    long expected = 16 
        + (long)F * 4
        + (long)F * 4
        + (long)F * H * 4
        + (long)H * 4
        + (long)H * C * 4
        + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    
    float *ptr = (float *)(hd + 4);
    float *feat_mean = ptr; ptr += F;
    float *feat_std = ptr; ptr += F;
    float *W1 = ptr; ptr += (long)F * H;
    float *b1 = ptr; ptr += H;
    float *W2 = ptr; ptr += (long)H * C;
    float *b2 = ptr;
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[20];
    float hidden[16];
    float logits[2];
    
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