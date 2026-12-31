```hypothesis
Family: label-diffmlp (difference-based MLP for anomaly detection).
Why: Sinusoidal anomalies (spikes, level shifts, frequency changes) manifest strongly in temporal derivatives (1st/2nd differences) and signal statistics, which a small MLP captures better than per-position linear model.
Failure: Dev accuracy ≤ label-linear baseline, or inference cost exceeds budget due to feature computation.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
HIDDEN = 16
LR = 1e-2
L2 = 1e-4
BATCH = 64
EPOCHS = 200
SAMPLES = 600000

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def dequantize(bytes_arr):
    return (bytes_arr.astype(np.float32) / 255.0) * 8.0 - 4.0

def extract_features(X_bytes):
    n = X_bytes.shape[0]
    X = dequantize(X_bytes)
    feats = np.zeros((n, 6), dtype=np.float32)
    for i in range(n):
        x = X[i]
        mean = x.mean()
        feats[i, 0] = mean
        std = x.std()
        feats[i, 1] = std
        diff1 = np.diff(x)
        feats[i, 2] = np.abs(diff1).max()
        diff2 = np.diff(diff1)
        feats[i, 3] = np.abs(diff2).max()
        feats[i, 4] = (x**2).mean()
        if std > 1e-6:
            feats[i, 5] = np.corrcoef(x[:-1], x[1:])[0,1]
        else:
            feats[i, 5] = 0.0
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    
    F = extract_features(X_bytes)
    n, fdim = F.shape
    
    fmean = F.mean(axis=0).astype(np.float32)
    fstd = F.std(axis=0).astype(np.float32)
    fstd[fstd < 1e-6] = 1.0
    Z = ((F - fmean) / fstd).astype(np.float32)
    
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (fdim, HIDDEN)) * math.sqrt(6.0 / fdim)).astype(np.float32)
    b1 = np.zeros(HIDDEN, np.float32)
    W2 = (rng.uniform(-1, 1, (HIDDEN, C)) * math.sqrt(6.0 / HIDDEN)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    
    t = 0
    max_epochs = min(EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            
            h = z @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2
            
            logits = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_out = (probs / len(yy)).astype(np.float32)
            
            grad_W2 = h_relu.T @ grad_out + L2 * W2
            grad_b2 = grad_out.sum(axis=0)
            grad_h = grad_out @ W2.T
            grad_h[h <= 0] = 0
            grad_W1 = z.T @ grad_h + L2 * W1
            grad_b1 = grad_h.sum(axis=0)
            
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    
    magic = 0x44494646
    version = 1
    out = struct.pack("<5i", magic, version, fdim, HIDDEN, C)
    out += fmean.tobytes() + fstd.tobytes()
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

static void compute_features(const unsigned char *bytes, float *feats) {
    float x[64];
    for (int i = 0; i < 64; i++) {
        x[i] = (bytes[i] / 255.0f) * 8.0f - 4.0f;
    }
    
    float mean = 0.0f;
    for (int i = 0; i < 64; i++) mean += x[i];
    mean /= 64.0f;
    feats[0] = mean;
    
    float var = 0.0f;
    for (int i = 0; i < 64; i++) {
        float d = x[i] - mean;
        var += d * d;
    }
    var /= 64.0f;
    float std = sqrtf(var);
    feats[1] = std;
    
    float max_diff1 = 0.0f;
    float diff1[63];
    for (int i = 0; i < 63; i++) {
        float d = x[i+1] - x[i];
        diff1[i] = d;
        float ad = d >= 0 ? d : -d;
        if (ad > max_diff1) max_diff1 = ad;
    }
    feats[2] = max_diff1;
    
    float max_diff2 = 0.0f;
    for (int i = 0; i < 62; i++) {
        float d = diff1[i+1] - diff1[i];
        float ad = d >= 0 ? d : -d;
        if (ad > max_diff2) max_diff2 = ad;
    }
    feats[3] = max_diff2;
    
    float energy = 0.0f;
    for (int i = 0; i < 64; i++) energy += x[i] * x[i];
    feats[4] = energy / 64.0f;
    
    float num = 0.0f, den = 0.0f;
    for (int i = 0; i < 63; i++) {
        num += (x[i] - mean) * (x[i+1] - mean);
        den += (x[i] - mean) * (x[i] - mean);
    }
    feats[5] = (den > 1e-10f) ? (num / den) : 0.0f;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    
    if (nw < 20 || hd[0] != 0x44494646) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int version = hd[1];
    if (version != 1) { fprintf(stderr, "bad weights version\n"); return 3; }
    int fdim = hd[2];
    int HIDDEN = hd[3];
    int C = hd[4];
    if (fdim != 6 || C != 2 || HIDDEN != 16) { fprintf(stderr, "bad weights dims\n"); return 3; }
    
    long expected = 20L + (long)fdim * 8 + (long)fdim * HIDDEN * 4 + (long)HIDDEN * 4 + (long)HIDDEN * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    
    float *ptr = (float *)(hd + 5);
    float *fmean = ptr; ptr += fdim;
    float *fstd = ptr; ptr += fdim;
    float *W1 = ptr; ptr += (long)fdim * HIDDEN;
    float *b1 = ptr; ptr += HIDDEN;
    float *W2 = ptr; ptr += (long)HIDDEN * C;
    float *b2 = ptr;
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feats[6];
    float hidden[16];
    float logits[2];
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        
        compute_features(xi, feats);
        
        for (int j = 0; j < fdim; j++) {
            feats[j] = (feats[j] - fmean[j]) / fstd[j];
        }
        
        for (int h = 0; h < HIDDEN; h++) {
            float sum = b1[h];
            for (int j = 0; j < fdim; j++) {
                sum += feats[j] * W1[(long)j * HIDDEN + h];
            }
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < HIDDEN; h++) {
                sum += hidden[h] * W2[(long)h * C + c];
            }
            logits[c] = sum;
        }
        
        unsigned char best = 0;
        if (logits[1] > logits[0]) best = 1;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```