```hypothesis
Family: label-anomfeat. Handcrafted temporal features (mean, std, max/mean absolute first/second differences, lag-1/2 autocorrelation, zero-crossing rate) capture the three anomaly types (spikes, level shifts, frequency changes) better than per-byte linear models. A tiny 8→16→2 MLP on these 8 features should exceed label-linear accuracy with far fewer weights (~400 vs ~33k) and lower per-item CPU cost. Failure mode: if anomalies are too subtle for these statistics, accuracy drops to majority baseline.
```
```python
"""label-anomfeat: feature-based anomaly detector with tiny MLP.
python3 -s -P train.py card.json train.in train.key weights.bin
Computes 8 features per 64-byte window, z-scores them, trains 8->16 ReLU -> 2 softmax with Adam.
Exports: magic 0x414E4F4D, d=8, H=16, C=2; float32 feat_mean[8], feat_std[8], W1[8][16], b1[16], W2[16][2], b2[2]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
H = 16


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, 8), dtype=np.float32)
    x = X.astype(np.float32)
    for i in range(n):
        xi = x[i]
        # 0: mean
        mu = xi.mean()
        f[i, 0] = mu
        # 1: std
        sd = xi.std()
        f[i, 1] = sd if sd > 1e-6 else 1.0
        # center
        xc = xi - mu
        # 2: max |diff1|
        diff1 = np.abs(xc[1:] - xc[:-1])
        f[i, 2] = diff1.max()
        # 3: mean |diff1|
        f[i, 3] = diff1.mean()
        # 4: max |diff2|
        diff2 = np.abs(xc[2:] - 2*xc[1:-1] + xc[:-2])
        f[i, 4] = diff2.max() if len(diff2) > 0 else 0.0
        # 5: autocorr lag 1
        num = (xc[1:] * xc[:-1]).sum()
        den = (xc * xc).sum()
        f[i, 5] = num / den if den > 1e-6 else 0.0
        # 6: autocorr lag 2
        num2 = (xc[2:] * xc[:-2]).sum()
        f[i, 6] = num2 / den if den > 1e-6 else 0.0
        # 7: zero crossing rate of centered signal
        signs = np.sign(xc)
        zc = ((signs[1:] * signs[:-1]) < 0).sum()
        f[i, 7] = zc / 63.0
    return f


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    # features
    F = compute_features(X)
    n, d = F.shape
    # z-score features
    feat_mean = F.mean(axis=0)
    feat_std = F.std(axis=0)
    feat_std[feat_std < 1e-6] = 1.0
    Z = ((F - feat_mean) / feat_std).astype(np.float32)
    # init MLP
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (d, H)) * math.sqrt(6.0 / d)).astype(np.float32)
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
            gh = g @ W2.T
            gh *= (a > 0)
            grads = [
                z.T @ gh + L2 * W1,
                gh.sum(0),
                h.T @ g + L2 * W2,
                g.sum(0)
            ]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    # pack weights
    magic = 0x414E4F4D  # 'ANOM'
    out = struct.pack("<4i", magic, d, H, C)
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
/* label-anomfeat inference: ./infer weights.bin in.rec N
 * Each input record: 64 bytes. Output: 1 byte class (0/1). */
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
    if (nw < 16 || hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 8 || H != 16 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16 + 4L * (2*d + d*H + H + H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    const float *p = (const float *)(hd + 4);
    const float *feat_mean = p; p += d;
    const float *feat_std = p; p += d;
    const float *W1 = p; p += (long)d * H;
    const float *b1 = p; p += H;
    const float *W2 = p; p += (long)H * C;
    const float *b2 = p;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[8], hidden[16], scores[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        // compute features
        float sum = 0.0f, sum2 = 0.0f;
        for (int j = 0; j < 64; j++) sum += xi[j];
        float mu = sum / 64.0f;
        for (int j = 0; j < 64; j++) {
            float d = xi[j] - mu;
            sum2 += d * d;
        }
        float sd = sqrtf(sum2 / 64.0f);
        if (sd < 1e-6f) sd = 1.0f;
        // centered
        float xc[64];
        for (int j = 0; j < 64; j++) xc[j] = xi[j] - mu;
        // max|diff1|, mean|diff1|
        float max_d1 = 0.0f, mean_d1 = 0.0f;
        for (int j = 1; j < 64; j++) {
            float ad = fabsf(xc[j] - xc[j-1]);
            if (ad > max_d1) max_d1 = ad;
            mean_d1 += ad;
        }
        mean_d1 /= 63.0f;
        // max|diff2|
        float max_d2 = 0.0f;
        for (int j = 2; j < 64; j++) {
            float ad = fabsf(xc[j] - 2.0f*xc[j-1] + xc[j-2]);
            if (ad > max_d2) max_d2 = ad;
        }
        // autocorr lag 1, 2
        float num1 = 0.0f, num2 = 0.0f, den = sum2;
        for (int j = 1; j < 64; j++) num1 += xc[j] * xc[j-1];
        for (int j = 2; j < 64; j++) num2 += xc[j] * xc[j-2];
        float ac1 = (den > 1e-6f) ? num1 / den : 0.0f;
        float ac2 = (den > 1e-6f) ? num2 / den : 0.0f;
        // zero crossing rate
        int zc = 0;
        for (int j = 1; j < 64; j++) if ((xc[j] > 0) != (xc[j-1] > 0)) zc++;
        float zcr = zc / 63.0f;
        // pack features
        feat[0] = mu; feat[1] = sd; feat[2] = max_d1; feat[3] = mean_d1;
        feat[4] = max_d2; feat[5] = ac1; feat[6] = ac2; feat[7] = zcr;
        // normalize
        for (int j = 0; j < 8; j++) feat[j] = (feat[j] - feat_mean[j]) / feat_std[j];
        // hidden layer
        for (int h = 0; h < 16; h++) {
            float acc = b1[h];
            for (int j = 0; j < 8; j++) acc += feat[j] * W1[(long)j * 16 + h];
            hidden[h] = acc > 0.0f ? acc : 0.0f;
        }
        // output layer
        for (int c = 0; c < 2; c++) {
            float acc = b2[c];
            for (int h = 0; h < 16; h++) acc += hidden[h] * W2[(long)h * 2 + c];
            scores[c] = acc;
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```