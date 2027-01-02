```hypothesis
Family: featmlp2. A small MLP on 20 hand-crafted time-series features (statistics, differences, autocorrelations) computed from the 64-byte window. Features target spike, level-shift, and frequency-change anomalies. Training: deterministic Adam on full train set (seed 1). Inference: C computes features, then 20->16 ReLU->2 softmax. Expects >0.975 dev accuracy at ~2000 instructions/item (beats label-linear 0.9695, cheaper than featmlp 6403). If dev accuracy <0.97, feature set is insufficient.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
H = 16          # hidden units
F = 20          # number of features
C = 2           # classes

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def bytes_to_float(arr):
    # quantized as (x+4)/8*255 -> x = (byte/255)*8 - 4
    return (arr.astype(np.float32) / 255.0) * 8.0 - 4.0

def compute_features(X):   # X: (n, 64) float32 in [-4,4]
    n = X.shape[0]
    feat = np.zeros((n, F), dtype=np.float32)
    # 0: mean, 1: std, 2: max, 3: min
    feat[:,0] = X.mean(axis=1)
    feat[:,1] = X.std(axis=1)
    feat[:,2] = X.max(axis=1)
    feat[:,3] = X.min(axis=1)
    # first differences
    d1 = X[:,1:] - X[:,:-1]          # (n,63)
    feat[:,4] = d1.mean(axis=1)      # 4
    feat[:,5] = d1.std(axis=1)       # 5
    feat[:,6] = d1.max(axis=1)       # 6
    feat[:,7] = d1.min(axis=1)       # 7
    feat[:,8] = np.abs(d1).mean(axis=1)   # 8
    feat[:,9] = np.abs(d1).max(axis=1)    # 9
    # second differences
    d2 = d1[:,1:] - d1[:,:-1]        # (n,62)
    feat[:,10] = d2.mean(axis=1)     # 10
    feat[:,11] = d2.std(axis=1)      # 11
    feat[:,12] = np.abs(d2).max(axis=1)   # 12
    # zero crossing rate of d1
    zc = ((d1[:,1:] * d1[:,:-1]) < 0).sum(axis=1) / 62.0
    feat[:,13] = zc                  # 13
    # autocorrelation lags 1..5
    for lag in range(1,6):
        if lag < 64:
            x1 = X[:,:-lag]
            x2 = X[:,lag:]
            num = (x1 * x2).sum(axis=1)
            den = np.sqrt((x1*x1).sum(axis=1) * (x2*x2).sum(axis=1)) + 1e-8
            feat[:,13+lag] = num / den   # 14..18
    # high-frequency energy (sum of squared second differences)
    feat[:,19] = (d2*d2).sum(axis=1)   # 19
    return feat

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64 and card["classes"] == 2
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    X = bytes_to_float(X_bytes)
    Z = compute_features(X)          # (n, F)
    n = Z.shape[0]

    # normalize features on training set
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0) + 1e-8
    Z = (Z - mu) / sd

    rng = np.random.default_rng(SEED)
    # init weights
    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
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
            idx = order[s:s+BATCH]
            z, yy = Z[idx], y[idx]
            # forward
            h = z @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2
            g = softmax_grad(logits, yy)
            # backward
            grad_W2 = h_relu.T @ g + L2 * W2
            grad_b2 = g.sum(axis=0)
            gh = g @ W2.T
            gh[h <= 0] = 0
            grad_W1 = z.T @ gh + L2 * W1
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

    # pack weights: magic, F, H, C; mu[F], sd[F], W1[F*H], b1[H], W2[H*C], b2[C]
    magic = 0x464D4C50  # 'FMLP'
    out = struct.pack("<4i", magic, F, H, C)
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hdr = (int32_t*)wb;
    if (hdr[0] != 0x464D4C50) { fprintf(stderr, "bad magic\n"); return 3; }
    int F = hdr[1], H = hdr[2], C = hdr[3];
    if (F != 20 || H != 16 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t expected = 16 + (size_t)F*4*2 + (size_t)F*H*4 + H*4 + (size_t)H*C*4 + C*4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *mu = (const float*)(hdr + 4);
    const float *sd = mu + F;
    const float *W1 = sd + F;
    const float *b1 = W1 + (size_t)F * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (size_t)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(F * sizeof(float));
    float *hidden = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // convert to float [-4,4]
        float samp[64];
        for (int j = 0; j < 64; j++) samp[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;

        // compute 20 features
        // 0 mean, 1 std, 2 max, 3 min
        float sum = 0, sum2 = 0, mx = -1e9, mn = 1e9;
        for (int j = 0; j < 64; j++) {
            float v = samp[j];
            sum += v; sum2 += v*v;
            if (v > mx) mx = v; if (v < mn) mn = v;
        }
        float mean = sum / 64.0f;
        float std = sqrtf(sum2/64.0f - mean*mean);
        feat[0] = mean; feat[1] = std; feat[2] = mx; feat[3] = mn;

        // first differences d1[63]
        float d1[63];
        for (int j = 0; j < 63; j++) d1[j] = samp[j+1] - samp[j];
        // 4 mean(d1), 5 std(d1), 6 max(d1), 7 min(d1), 8 mean|d1|, 9 max|d1|
        sum = 0; sum2 = 0; mx = -1e9; mn = 1e9; float sumabs = 0, maxabs = 0;
        for (int j = 0; j < 63; j++) {
            float v = d1[j];
            sum += v; sum2 += v*v;
            if (v > mx) mx = v; if (v < mn) mn = v;
            float av = fabsf(v); sumabs += av; if (av > maxabs) maxabs = av;
        }
        feat[4] = sum / 63.0f;
        feat[5] = sqrtf(sum2/63.0f - feat[4]*feat[4]);
        feat[6] = mx; feat[7] = mn;
        feat[8] = sumabs / 63.0f; feat[9] = maxabs;

        // second differences d2[62]
        float d2[62];
        for (int j = 0; j < 62; j++) d2[j] = d1[j+1] - d1[j];
        // 10 mean(d2), 11 std(d2), 12 max|d2|
        sum = 0; sum2 = 0; maxabs = 0;
        for (int j = 0; j < 62; j++) {
            float v = d2[j];
            sum += v; sum2 += v*v;
            float av = fabsf(v); if (av > maxabs) maxabs = av;
        }
        feat[10] = sum / 62.0f;
        feat[11] = sqrtf(sum2/62.0f - feat[10]*feat[10]);
        feat[12] = maxabs;

        // 13 zero crossing rate of d1
        int zc = 0;
        for (int j = 0; j < 62; j++) if (d1[j] * d1[j+1] < 0) zc++;
        feat[13] = zc / 62.0f;

        // 14..18 autocorr lags 1..5
        for (int lag = 1; lag <= 5; lag++) {
            float num = 0, den1 = 0, den2 = 0;
            for (int j = 0; j < 64 - lag; j++) {
                num += samp[j] * samp[j+lag];
                den1 += samp[j] * samp[j];
                den2 += samp[j+lag] * samp[j+lag];
            }
            feat[13+lag] = num / (sqrtf(den1*den2) + 1e-8f);
        }

        // 19 high-freq energy sum(d2^2)
        float hfe = 0;
        for (int j = 0; j < 62; j++) hfe += d2[j] * d2[j];
        feat[19] = hfe;

        // normalize
        for (int f = 0; f < F; f++) feat[f] = (feat[f] - mu[f]) / sd[f];

        // hidden layer
        for (int h = 0; h < H; h++) {
            float acc = b1[h];
            for (int f = 0; f < F; f++) acc += feat[f] * W1[(size_t)f * H + h];
            hidden[h] = acc > 0 ? acc : 0;
        }
        // output
        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            for (int h = 0; h < H; h++) acc += hidden[h] * W2[(size_t)h * C + c];
            logits[c] = acc;
        }
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```