```hypothesis
Family tsfeat: handcrafted time-series features (differences, autocorrelations, peaks, moments) capture the three anomaly types (spike, level shift, frequency change) better than raw bytes. A small MLP (24→16→2) on these features should exceed label-linear's 0.9695 dev accuracy at similar inference cost. If dev accuracy ≤0.97, the features are insufficient.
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

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):
    n, d = X.shape
    assert d == 64
    Xf = X.astype(np.float32)
    Xc = Xf - 127.5
    F = 24
    out = np.zeros((n, F), dtype=np.float32)
    for i in range(n):
        x = Xf[i]
        xc = Xc[i]
        diff1 = np.diff(x)
        diff2 = np.diff(diff1)
        out[i,0] = x.mean()
        out[i,1] = x.std()
        out[i,2] = np.abs(diff1).max()
        out[i,3] = np.abs(diff1).mean()
        out[i,4] = np.abs(diff2).max()
        out[i,5] = np.abs(diff2).mean()
        out[i,6] = ((xc[:-1] * xc[1:]) < 0).sum()
        out[i,7] = x.max()
        out[i,8] = x.min()
        out[i,9] = x.max() - x.min()
        if x.std() > 1e-6:
            out[i,10] = np.corrcoef(x[:-1], x[1:])[0,1]
            out[i,11] = np.corrcoef(x[:-2], x[2:])[0,1]
            out[i,12] = np.corrcoef(x[:-4], x[4:])[0,1]
            out[i,13] = np.corrcoef(x[:-8], x[8:])[0,1]
        else:
            out[i,10] = out[i,11] = out[i,12] = out[i,13] = 0.0
        var1 = x[:32].var()
        var2 = x[32:].var()
        out[i,14] = var1 / (var2 + 1e-6)
        peaks_mask = (x[1:-1] > x[:-2]) & (x[1:-1] > x[2:])
        out[i,15] = peaks_mask.sum()
        if peaks_mask.any():
            peak_vals = x[1:-1][peaks_mask]
            left = x[:-2][peaks_mask]
            right = x[2:][peaks_mask]
            prom = peak_vals - np.maximum(left, right)
            out[i,16] = prom.max()
        else:
            out[i,16] = 0.0
        out[i,17] = (diff2**2).sum()
        m2 = ((x - x.mean())**2).mean()
        m3 = ((x - x.mean())**3).mean()
        out[i,18] = m3 / (m2**1.5 + 1e-6)
        m4 = ((x - x.mean())**4).mean()
        out[i,19] = m4 / (m2**2 + 1e-6) - 3
        out[i,20] = np.median(np.abs(x - np.median(x)))
        out[i,21] = np.abs(xc).max()
        out[i,22] = ((x - x.mean()) > 2*x.std()).sum()
        out[i,23] = ((x - x.mean()) < -2*x.std()).sum()
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2
    
    Z = compute_features(X_bytes)
    n, F = Z.shape
    
    mean = Z.mean(axis=0)
    std = Z.std(axis=0)
    std[std < 1e-6] = 1.0
    Z = (Z - mean) / std
    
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
            
            logits = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            
            gh = g @ W2.T
            gh[a <= 0] = 0
            grads = [
                z.T @ gh + L2 * W1,
                gh.sum(axis=0),
                h.T @ g + L2 * W2,
                g.sum(axis=0)
            ]
            
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    
    out = struct.pack("<4i", 0x54534654, F, H, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += params[0].astype("<f4").tobytes()
    out += params[1].astype("<f4").tobytes()
    out += params[2].astype("<f4").tobytes()
    out += params[3].astype("<f4").tobytes()
    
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

static int cmp_float(const void *a, const void *b) {
    float fa = *(const float*)a, fb = *(const float*)b;
    return (fa > fb) - (fa < fb);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x54534654) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (C != 2 || F != 24) { fprintf(stderr, "bad weights dims\n"); return 3; }
    
    long expected = 16 + 4L * (2L*F + (long)F*H + H + (long)H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }
    
    const float *mean = (const float *)(hd + 4);
    const float *std = mean + F;
    const float *W1 = std + F;
    const float *b1 = W1 + (long)F * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *features = malloc(F * sizeof(float));
    float *hidden = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];
        
        float sum = 0.0f;
        for (int j = 0; j < 64; j++) sum += xf[j];
        float mean_x = sum / 64.0f;
        features[0] = mean_x;
        
        float var = 0.0f;
        for (int j = 0; j < 64; j++) { float d = xf[j] - mean_x; var += d*d; }
        var /= 64.0f;
        float std_x = sqrtf(var);
        features[1] = std_x;
        
        float diff1[63], diff2[62];
        for (int j = 0; j < 63; j++) diff1[j] = xf[j+1] - xf[j];
        for (int j = 0; j < 62; j++) diff2[j] = diff1[j+1] - diff1[j];
        
        float max_abs_diff1 = 0.0f;
        for (int j = 0; j < 63; j++) { float a = fabsf(diff1[j]); if (a > max_abs_diff1) max_abs_diff1 = a; }
        features[2] = max_abs_diff1;
        
        float sum_abs_diff1 = 0.0f;
        for (int j = 0; j < 63; j++) sum_abs_diff1 += fabsf(diff1[j]);
        features[3] = sum_abs_diff1 / 63.0f;
        
