```hypothesis
We propose a feature-based MLP family ("anomfeat") that computes 10 handcrafted time-series features from each 64-sample window and classifies with a small 1-hidden-layer MLP (16 units). The features capture mean, spread, spikes (via max differences), level shifts (via mean/std), and frequency changes (via autocorrelations). This should exceed label-linear accuracy (which only uses per-byte normalized values) while remaining fast: feature extraction is O(64) and the MLP has only ~10*16 + 16*2 = 192 multiply-adds per item. If dev accuracy does not reach 0.98, the feature set is insufficient.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 100
H = 16          # hidden units
F = 10          # number of features
C = 2           # classes
MAGIC = 0x414E4F46  # "ANOF"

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
    feats = np.zeros((n, F), dtype=np.float32)
    # convert to float in [-4,4]
    x = (X_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0
    for i in range(n):
        xi = x[i]
        # 1. mean
        mean = xi.mean()
        # 2. std
        std = xi.std()
        # 3. range
        r = xi.max() - xi.min()
        # first and second differences
        d1 = xi[1:] - xi[:-1]
        d2 = xi[2:] - 2*xi[1:-1] + xi[:-2]
        # 4. max absolute first difference
        max_abs_d1 = np.abs(d1).max()
        # 5. max absolute second difference
        max_abs_d2 = np.abs(d2).max()
        # 6. mean absolute first difference
        mean_abs_d1 = np.abs(d1).mean()
        # 7. mean absolute second difference
        mean_abs_d2 = np.abs(d2).mean()
        # 8. autocorrelation lag 1
        if std > 1e-6:
            ac1 = np.sum(xi[:-1] * xi[1:]) / np.sum(xi * xi)
            ac2 = np.sum(xi[:-2] * xi[2:]) / np.sum(xi * xi)
        else:
            ac1 = 0.0
            ac2 = 0.0
        # 9. sum of squares of first differences (energy of derivative)
        energy_d1 = np.sum(d1 * d1)
        feats[i] = [mean, std, r, max_abs_d1, max_abs_d2,
                    mean_abs_d1, mean_abs_d2, ac1, ac2, energy_d1]
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]
    # extract features
    feats = extract_features(X_bytes)
    # normalize features
    feat_mean = feats.mean(axis=0)
    feat_std = feats.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    Z = (feats - feat_mean) / feat_std
    # MLP initialization
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # forward
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            # softmax and gradient
            logits = logits - logits.max(axis=1, keepdims=True)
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
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    # pack weights
    # header: magic, F, H, C
    out = struct.pack("<4i", MAGIC, F, H, C)
    # feature means and stds
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    # MLP weights
    out += params[0].astype("<f4").tobytes()  # W1
    out += params[1].astype("<f4").tobytes()  # b1
    out += params[2].astype("<f4").tobytes()  # W2
    out += params[3].astype("<f4").tobytes()  # b2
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 16 || hd[0] != 0x414E4F46) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (C != 2 || F != 10 || H != 16) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    // expected size: header(16) + feat_mean(F*4) + feat_std(F*4) + W1(F*H*4) + b1(H*4) + W2(H*C*4) + b2(C*4)
    long expected = 16 + 4L * (2*F + F*H + H + H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }
    const float *ptr = (const float *)(hd + 4);
    const float *feat_mean = ptr; ptr += F;
    const float *feat_std = ptr; ptr += F;
    const float *W1 = ptr; ptr += F * H;
    const float *b1 = ptr; ptr += H;
    const float *W2 = ptr; ptr += H * C;
    const float *b2 = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(F * sizeof(float));
    float *hidden = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        // convert to float [-4,4]
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;
        // compute features
        float mean = 0.0f;
        for (int j = 0; j < 64; j++) mean += xf[j];
        mean /= 64.0f;
        float var = 0.0f;
        for (int j = 0; j < 64; j++) { float d = xf[j] - mean; var += d*d; }
        float std = sqrtf(var / 64.0f);
        float minv = xf[0], maxv = xf[0];
        for (int j = 1; j < 64; j++) { if (xf[j] < minv) minv = xf[j]; if (xf[j] > maxv) maxv = xf[j]; }
        float range = maxv - minv;
        float max_abs_d1 = 0.0f, max_abs_d2 = 0.0f;
        float sum_abs_d1 = 0.0f, sum_abs_d2 = 0.0f;
        float ac1_num = 0.0f, ac2_num = 0.0f, ac_den = 0.0f;
        float energy_d1 = 0.0f;
        for (int j = 0; j < 64; j++) ac_den += xf[j] * xf[j];
        for (int j = 1; j < 64; j++) {
            float d1 = xf[j] - xf[j-1];
            float ad1 = fabsf(d1);
            if (ad1 > max_abs_d1) max_abs_d1 = ad1;
            sum_abs_d1 += ad1;
            energy_d1 += d1 * d1;
            ac1_num += xf[j-1] * xf[j];
        }
        for (int j = 2; j < 64; j++) {
            float d2 = xf[j] - 2*xf[j-1] + xf[j-2];
            float ad2 = fabsf(d2);
            if (ad2 > max_abs_d2) max_abs_d2 = ad2;
            sum_abs_d2 += ad2;
            ac2_num += xf[j-2] * xf[j];
        }
        float ac1 = (ac_den > 1e-6f) ? ac1_num / ac_den : 0.0f;
        float ac2 = (ac_den > 1e-6f) ? ac2_num / ac_den : 0.0f;
        float mean_abs_d1 = sum_abs_d1 / 63.0f;
        float mean_abs_d2 = sum_abs_d2 / 62.0f;
        feat[0] = mean; feat[1] = std; feat[2] = range;
        feat[3] = max_abs_d1; feat[4] = max_abs_d2;
        feat[5] = mean_abs_d1; feat[6] = mean_abs_d2;
        feat[7] = ac1; feat[8] = ac2; feat[9] = energy_d1;
        // normalize
        for (int f = 0; f < F; f++) feat[f] = (feat[f] - feat_mean[f]) / feat_std[f];
        // hidden layer
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int f = 0; f < F; f++) sum += feat[f] * W1[f * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        // output layer
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[h * C + c];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        if (logits[1] > logits[0]) best = 1;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```