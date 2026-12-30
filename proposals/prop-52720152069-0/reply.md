```hypothesis
Family: label-stat — statistical feature extractor (mean, variance, max diff, half-window means, zero-crossings, min/max, 4-bin histogram) fed to a tiny 1-hidden-layer MLP (H=16). Why: anomalies are spike (large 1st diff), level shift (half-window mean diff), frequency change (zero-crossing rate); these 11 hand-crafted features capture them with near-zero compute. Failure mode: if dev accuracy ≤ label-linear (≈90%) or CPU cost > 2× label-linear, the family is not worthwhile.
```

```python
"""label-stat: statistical features + 1-hidden-layer MLP for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed=1, single thread)
Features (11): mean, variance, max|diff|, mean_first_half - mean_second_half, zero_crossings,
min, max, 4-bin histogram (edges at 64,128,192). MLP: 11→16 ReLU→2 softmax. Adam lr=3e-3, L2=1e-4.
Exports: magic 0x53544154, d=11, H=16, C=2; float32 W1[11,16], b1[16], W2[16,2], b2[2]."""
import json, math, struct, sys
import numpy as np

H, C = 16, 2
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def dequantize(b):
    # inverse of (x+4)/8*255 clipped to 0..255
    return (b.astype(np.float32) / 255.0 * 8.0) - 4.0

def extract_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, 11), np.float32)
    x = dequantize(X)
    # 0: mean
    f[:, 0] = x.mean(axis=1)
    # 1: variance
    f[:, 1] = x.var(axis=1)
    # 2: max absolute first difference
    diff = np.diff(x, axis=1)
    f[:, 2] = np.abs(diff).max(axis=1)
    # 3: mean first half - mean second half
    f[:, 3] = x[:, :32].mean(axis=1) - x[:, 32:].mean(axis=1)
    # 4: zero crossings (sign changes)
    signs = np.sign(x)
    zc = ((signs[:, :-1] * signs[:, 1:]) < 0).sum(axis=1)
    f[:, 4] = zc.astype(np.float32)
    # 5: min
    f[:, 5] = x.min(axis=1)
    # 6: max
    f[:, 6] = x.max(axis=1)
    # 7-10: 4-bin histogram (edges at -2, 0, 2, 4 in dequantized ~ 64,128,192 quantized)
    # quantized edges: (-2+4)/8*255=63.75→64, (0+4)/8*255=127.5→128, (2+4)/8*255=191.25→192
    bins = np.array([64, 128, 192], dtype=np.uint8)
    for i in range(n):
        hist, _ = np.histogram(X[i], bins=[0, 64, 128, 192, 256])
        f[i, 7:11] = hist.astype(np.float32)
    # Standardize features on training set
    return f

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    F = extract_features(X)
    # Standardize
    mu, sd = F.mean(axis=0), F.std(axis=0)
    sd[sd == 0] = 1.0
    Z = ((F - mu) / sd).astype(np.float32)
    k = Z.shape[1]  # 11
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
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
            # backprop
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(axis=0)
            gh = (g @ W2.T) * (a > 0)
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
    # Pack weights: magic, d, H, C, mu[11], sd[11], W1[11,16], b1[16], W2[16,2], b2[2]
    out = struct.pack("<4i", 0x53544154, 11, H, C)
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
/* label-stat: statistical features + 1-hidden-layer MLP.
 * ./infer weights.bin in.rec N  → writes N single-byte class records to stdout. */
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
    if (nw < 16 || hd[0] != 0x53544154) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 11 || H != 16 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 16 + 4L * (d + d + d * H + H + H * C + C);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }
    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + d;
    const float *W1 = sd + d;
    const float *b1 = W1 + (long)d * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * d);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        /* Dequantize and compute features in one pass */
        float sum = 0.0f, sum2 = 0.0f;
        float minv = 1e9f, maxv = -1e9f;
        float prev = (xi[0] / 255.0f * 8.0f) - 4.0f;
        float max_diff = 0.0f;
        float sum_first = 0.0f, sum_second = 0.0f;
        int zc = 0;
        int hist[4] = {0};
        float x0 = prev;
        if (xi[0] < 64) hist[0]++; else if (xi[0] < 128) hist[1]++; else if (xi[0] < 192) hist[2]++; else hist[3]++;
        sum += x0; sum2 += x0 * x0;
        minv = fminf(minv, x0); maxv = fmaxf(maxv, x0);
        sum_first += x0;

        for (int j = 1; j < 64; j++) {
            float xj = (xi[j] / 255.0f * 8.0f) - 4.0f;
            float diff = xj - prev;
            float ad = fabsf(diff);
            if (ad > max_diff) max_diff = ad;
            if (prev * xj < 0.0f) zc++;
            prev = xj;
            sum += xj; sum2 += xj * xj;
            minv = fminf(minv, xj); maxv = fmaxf(maxv, xj);
            if (j < 32) sum_first += xj; else sum_second += xj;
            if (xi[j] < 64) hist[0]++; else if (xi[j] < 128) hist[1]++; else if (xi[j] < 192) hist[2]++; else hist[3]++;
        }
        float mean = sum / 64.0f;
        float var = sum2 / 64.0f - mean * mean;
        if (var < 0) var = 0;
        feat[0] = mean;
        feat[1] = var;
        feat[2] = max_diff;
        feat[3] = (sum_first - sum_second) / 32.0f;
        feat[4] = (float)zc;
        feat[5] = minv;
        feat[6] = maxv;
        feat[7] = (float)hist[0];
        feat[8] = (float)hist[1];
        feat[9] = (float)hist[2];
        feat[10] = (float)hist[3];

        /* Standardize */
        for (int j = 0; j < d; j++) feat[j] = (feat[j] - mu[j]) / sd[j];

        /* Hidden layer: ReLU(W1^T feat + b1) */
        for (int h = 0; h < H; h++) {
            float acc = b1[h];
            for (int j = 0; j < d; j++) acc += feat[j] * W1[(long)j * H + h];
            hidden[h] = acc > 0.0f ? acc : 0.0f;
        }
        /* Output layer */
        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            for (int h = 0; h < H; h++) acc += hidden[h] * W2[(long)h * C + c];
            logits[c] = acc;
        }
        /* Argmax (first max wins) */
        unsigned char best = 0;
        if (logits[1] > logits[0]) best = 1;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```