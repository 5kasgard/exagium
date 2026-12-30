```hypothesis
Family: anomfeat (anomaly-tailored features + small MLP). The task injects spikes, level shifts, and frequency changes into 64-sample sinusoids. Hand-crafted temporal features (raw, 1st/2nd differences, local mean/std, zero-crossing rate) isolate these signatures better than per-byte tables. A 1-hidden-layer MLP (H=32) on ~250 features stays fast at inference (table lookups + small dense layer) and should exceed label-linear's accuracy. Failure: dev accuracy ≤ label-linear or inference cost > 2× label-linear.
```

```python
"""anomfeat: anomaly-tailored feature extractor + 1-hidden-layer MLP for 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Features per window (64 samples → ~250 features): raw z-scored, 1st diff, 2nd diff, local mean/std (win=8),
zero-crossing count, peak count. Hidden ReLU units H=32. Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Exported as float32 tables: magic 0x414E4F46, d_feat, H, C; T[d_feat][256] not used; instead W1[d_feat][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

H = 32
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):
    """X: (n, 64) uint8 → features (n, d_feat) float32"""
    n = X.shape[0]
    x = X.astype(np.float32) / 255.0 * 8.0 - 4.0  # reverse quantization: back to approx original scale
    
    feats = []
    
    # 1. Raw values (64)
    feats.append(x)
    
    # 2. First differences (63)
    diff1 = x[:, 1:] - x[:, :-1]
    feats.append(diff1)
    
    # 3. Second differences (62)
    diff2 = diff1[:, 1:] - diff1[:, :-1]
    feats.append(diff2)
    
    # 4. Local mean/std over windows of 8 (8 windows × 2 = 16)
    win = 8
    n_win = 64 // win
    local_mean = x.reshape(n, n_win, win).mean(axis=2)
    local_std = x.reshape(n, n_win, win).std(axis=2) + 1e-6
    feats.append(local_mean)
    feats.append(local_std)
    
    # 5. Zero-crossing count per window (8) + total (1) = 9
    # Zero-crossing on diff1 (sign changes)
    zc_win = ((diff1[:, :-1] * diff1[:, 1:]) < 0).reshape(n, n_win, win - 1).sum(axis=2)
    zc_total = zc_win.sum(axis=1, keepdims=True)
    feats.append(zc_win)
    feats.append(zc_total)
    
    # 6. Peak count per window (8) + total (1) = 9
    # Peak: diff1 changes from + to -
    peak_win = ((diff1[:, :-1] > 0) & (diff1[:, 1:] < 0)).reshape(n, n_win, win - 1).sum(axis=2)
    peak_total = peak_win.sum(axis=1, keepdims=True)
    feats.append(peak_win)
    feats.append(peak_total)
    
    # 7. Global stats (4): mean, std, max, min of raw
    feats.append(x.mean(axis=1, keepdims=True))
    feats.append(x.std(axis=1, keepdims=True) + 1e-6)
    feats.append(x.max(axis=1, keepdims=True))
    feats.append(x.min(axis=1, keepdims=True))
    
    Z = np.concatenate(feats, axis=1).astype(np.float32)
    return Z


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    
    # Extract features
    Z = extract_features(X)
    n, d_feat = Z.shape
    
    # Standardize features using training statistics
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0) + 1e-6
    Z = (Z - mu) / sd
    
    rng = np.random.default_rng(SEED)
    
    # Initialize weights
    W1 = (rng.uniform(-1, 1, (d_feat, H)) * math.sqrt(6.0 / d_feat)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    
    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)
    
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            
            # Forward
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            g = softmax_grad(logits, yy)
            
            # Backward
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(0)
            gh = (g @ W2.T) * (a > 0)
            grad_W1 = z.T @ gh + L2 * W1
            grad_b1 = gh.sum(0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    
    # Export weights: magic, d_feat, H, C; then mu[d_feat], sd[d_feat], W1[d_feat][H], b1[H], W2[H][C], b2[C]
    magic = 0x414E4F46  # "ANOF"
    out = struct.pack("<4i", magic, d_feat, H, C)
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
/* anomfeat inference: ./infer weights.bin in.rec N
 * Input: 64-byte windows. Output: 1 byte class (0 or 1).
 * Weights format: magic(0x414E4F46), d_feat, H, C; mu[d_feat], sd[d_feat], W1[d_feat][H], b1[H], W2[H][C], b2[C] */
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
    if (nw < 16 || hd[0] != 0x414E4F46) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d_feat = hd[1], H = hd[2], C = hd[3];
    if (C != 2 || H != 32 || d_feat <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    
    const float *p = (const float *)(hd + 4);
    const float *mu = p; p += d_feat;
    const float *sd = p; p += d_feat;
    const float *W1 = p; p += (long)d_feat * H;
    const float *b1 = p; p += H;
    const float *W2 = p; p += (long)H * C;
    const float *b2 = p;
    
    // Verify total size
    long expected = 16 + 4L * (2L * d_feat + (long)d_feat * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * d_feat);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    float xf[64];
    float diff1[63];
    float diff2[62];
    float local_mean[8];
    float local_std[8];
    int zc_win[8];
    int peak_win[8];
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        
        // Convert to float [-4, 4]
        for (int j = 0; j < 64; j++) xf[j] = xi[j] / 255.0f * 8.0f - 4.0f;
        
        // 1. Raw (64)
        int fi = 0;
        for (int j = 0; j < 64; j++) feat[fi++] = xf[j];
        
        // 2. First diff (63)
        for (int j = 0; j < 63; j++) diff1[j] = xf[j+1] - xf[j];
        for (int j = 0; j < 63; j++) feat[fi++] = diff1[j];
        
        // 3. Second diff (62)
        for (int j = 0; j < 62; j++) diff2[j] = diff1[j+1] - diff1[j];
        for (int j = 0; j < 62; j++) feat[fi++] = diff2[j];
        
        // 4. Local mean/std over 8 windows of 8 (16)
        for (int w = 0; w < 8; w++) {
            float sum = 0, sum2 = 0;
            for (int j = 0; j < 8; j++) {
                float v = xf[w*8 + j];
                sum += v; sum2 += v*v;
            }
            local_mean[w] = sum / 8.0f;
            float var = sum2 / 8.0f - local_mean[w] * local_mean[w];
            local_std[w] = sqrtf(var + 1e-6f);
        }
        for (int w = 0; w < 8; w++) feat[fi++] = local_mean[w];
        for (int w = 0; w < 8; w++) feat[fi++] = local_std[w];
        
        // 5. Zero-crossing per window (8) + total (1) = 9
        int zc_total = 0;
        for (int w = 0; w < 8; w++) {
            int cnt = 0;
            for (int j = 0; j < 7; j++) {
                float d1 = diff1[w*8 + j];
                float d2 = diff1[w*8 + j + 1];
                if (d1 * d2 < 0) cnt++;
            }
            zc_win[w] = cnt;
            zc_total += cnt;
            feat[fi++] = (float)cnt;
        }
        feat[fi++] = (float)zc_total;
        
        // 6. Peak count per window (8) + total (1) = 9
        int peak_total = 0;
        for (int w = 0; w < 8; w++) {
            int cnt = 0;
            for (int j = 0; j < 7; j++) {
                float d1 = diff1[w*8 + j];
                float d2 = diff1[w*8 + j + 1];
                if (d1 > 0 && d2 < 0) cnt++;
            }
            peak_win[w] = cnt;
            peak_total += cnt;
            feat[fi++] = (float)cnt;
        }
        feat[fi++] = (float)peak_total;
        
        // 7. Global stats (4)
        float gsum = 0, gsum2 = 0, gmax = xf[0], gmin = xf[0];
        for (int j = 0; j < 64; j++) {
            gsum += xf[j];
            gsum2 += xf[j] * xf[j];
            if (xf[j] > gmax) gmax = xf[j];
            if (xf[j] < gmin) gmin = xf[j];
        }
        float gmean = gsum / 64.0f;
        float gvar = gsum2 / 64.0f - gmean * gmean;
        feat[fi++] = gmean;
        feat[fi++] = sqrtf(gvar + 1e-6f);
        feat[fi++] = gmax;
        feat[fi++] = gmin;
        
        if (fi != d_feat) { fprintf(stderr, "feature count mismatch: %d vs %d\n", fi, d_feat); return 3; }
        
        // Standardize
        for (int j = 0; j < d_feat; j++) feat[j] = (feat[j] - mu[j]) / sd[j];
        
        // Hidden layer: h = ReLU(feat @ W1 + b1)
        for (int h = 0; h < H; h++) {
            float acc = b1[h];
            for (int j = 0; j < d_feat; j++) acc += feat[j] * W1[(long)j * H + h];
            hidden[h] = acc > 0 ? acc : 0;
        }
        
        // Output layer: logits = hidden @ W2 + b2
        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            for (int h = 0; h < H; h++) acc += hidden[h] * W2[(long)h * C + c];
            logits[c] = acc;
        }
        
        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    
    return 0;
}
```