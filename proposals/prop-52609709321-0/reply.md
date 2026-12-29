```hypothesis
Family: label-statmlp. Uses 10 handcrafted time-series features (mean, std, max diff, level shift, zero-crossings, autocorr) fed into a small MLP (16 hidden ReLU). Should capture spike, level-shift, and frequency-change anomalies better than per-byte linear. Failure: if features are insufficiently discriminative, accuracy stays near label-linear (~0.95).
```

```python
"""label-statmlp: statistical features + small MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic, n_feat, H, C, feat_mean, feat_std, W1, b1, W2, b2 (all float32)."""
import json, math, struct, sys

import numpy as np

H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x53544D4C  # "STML"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    Xf = X.astype(np.float32)
    feats = np.zeros((n, 10), dtype=np.float32)
    # 0: mean
    feats[:, 0] = Xf.mean(axis=1)
    # 1: std
    feats[:, 1] = Xf.std(axis=1)
    # 2: max
    feats[:, 2] = Xf.max(axis=1)
    # 3: min
    feats[:, 3] = Xf.min(axis=1)
    # 4: max absolute first difference
    diff1 = np.abs(np.diff(Xf, axis=1))
    feats[:, 4] = diff1.max(axis=1)
    # 5: max absolute second difference
    diff2 = np.abs(np.diff(Xf, n=2, axis=1))
    feats[:, 5] = diff2.max(axis=1)
    # 6: mean first half - mean second half
    feats[:, 6] = Xf[:, :32].mean(axis=1) - Xf[:, 32:].mean(axis=1)
    # 7: std first half - std second half
    feats[:, 7] = Xf[:, :32].std(axis=1) - Xf[:, 32:].std(axis=1)
    # 8: zero crossings (after subtracting mean)
    Xc = Xf - feats[:, 0:1]
    signs = np.sign(Xc)
    # avoid zeros: treat zero as positive? but data is continuous-ish, zeros unlikely.
    # count sign changes
    zero_cross = ((signs[:, 1:] * signs[:, :-1]) < 0).sum(axis=1)
    feats[:, 8] = zero_cross.astype(np.float32)
    # 9: autocorrelation at lag 1
    # corr = sum((x[i]-mu)*(x[i-1]-mu)) / sum((x-mu)^2)
    num = (Xc[:, 1:] * Xc[:, :-1]).sum(axis=1)
    den = (Xc * Xc).sum(axis=1) + 1e-8
    feats[:, 9] = num / den
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]

    # compute features
    feats = compute_features(X_bytes)  # (n, 10)
    n_feat = feats.shape[1]

    # normalize features
    feat_mean = feats.mean(axis=0).astype(np.float32)
    feat_std = feats.std(axis=0).astype(np.float32)
    feat_std[feat_std == 0] = 1.0
    feats = (feats - feat_mean) / feat_std

    rng = np.random.default_rng(SEED)
    # init weights
    W1 = (rng.uniform(-1, 1, (n_feat, H)) * math.sqrt(6.0 / n_feat)).astype(np.float32)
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
            z, yy = feats[idx], y[idx]
            # forward
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            # softmax grad
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)  # (B, C)
            # backprop
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(axis=0)
            gh = g @ W2.T
            gh[a <= 0] = 0  # ReLU mask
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

    # pack weights
    out = struct.pack("<4i", MAGIC, n_feat, H, C)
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
/* label-statmlp inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: 1 byte class (0/1). */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x53544D4C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_feat = (int)hd[1], H = (int)hd[2], C = (int)hd[3];
    if (C != 2 || n_feat != 10 || H != 16) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    // expected size: 4*4 + n_feat*4*2 + n_feat*H*4 + H*4 + H*C*4 + C*4
    long expected = 16 + (long)n_feat * 8 * 4 + (long)n_feat * H * 4 + (long)H * 4 + (long)H * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *feat_mean = (const float *)(hd + 4);
    const float *feat_std = feat_mean + n_feat;
    const float *W1 = feat_std + n_feat;
    const float *b1 = W1 + (long)n_feat * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[10], hidden[16], logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // compute features
        float sum = 0.0f, sum_sq = 0.0f;
        float max_v = xi[0], min_v = xi[0];
        for (int j = 0; j < 64; j++) {
            float v = (float)xi[j];
            sum += v;
            sum_sq += v * v;
            if (v > max_v) max_v = v;
            if (v < min_v) min_v = v;
        }
        float mean = sum / 64.0f;
        float std = sqrtf(sum_sq / 64.0f - mean * mean);
        if (std < 1e-6f) std = 1e-6f;

        feat[0] = mean;
        feat[1] = std;
        feat[2] = max_v;
        feat[3] = min_v;

        // max absolute first diff
        float max_diff1 = 0.0f;
        for (int j = 1; j < 64; j++) {
            float d = fabsf((float)xi[j] - (float)xi[j-1]);
            if (d > max_diff1) max_diff1 = d;
        }
        feat[4] = max_diff1;

        // max absolute second diff
        float max_diff2 = 0.0f;
        for (int j = 2; j < 64; j++) {
            float d = fabsf((float)xi[j] - 2.0f*(float)xi[j-1] + (float)xi[j-2]);
            if (d > max_diff2) max_diff2 = d;
        }
        feat[5] = max_diff2;

        // mean first half - mean second half
        float sum_first = 0.0f, sum_second = 0.0f;
        for (int j = 0; j < 32; j++) sum_first += (float)xi[j];
        for (int j = 32; j < 64; j++) sum_second += (float)xi[j];
        feat[6] = sum_first / 32.0f - sum_second / 32.0f;

        // std first half - std second half
        float mean_first = sum_first / 32.0f, mean_second = sum_second / 32.0f;
        float sq_first = 0.0f, sq_second = 0.0f;
        for (int j = 0; j < 32; j++) {
            float d = (float)xi[j] - mean_first;
            sq_first += d * d;
        }
        for (int j = 32; j < 64; j++) {
            float d = (float)xi[j] - mean_second;
            sq_second += d * d;
        }
        float std_first = sqrtf(sq_first / 32.0f);
        float std_second = sqrtf(sq_second / 32.0f);
        feat[7] = std_first - std_second;

        // zero crossings (after subtracting overall mean)
        int zero_cross = 0;
        float prev = (float)xi[0] - mean;
        for (int j = 1; j < 64; j++) {
            float cur = (float)xi[j] - mean;
            if (prev * cur < 0.0f) zero_cross++;
            prev = cur;
        }
        feat[8] = (float)zero_cross;

        // autocorrelation lag 1
        float num = 0.0f, den = 0.0f;
        for (int j = 0; j < 64; j++) {
            float d = (float)xi[j] - mean;
            den += d * d;
            if (j < 63) num += d * ((float)xi[j+1] - mean);
        }
        feat[9] = (den > 1e-8f) ? num / den : 0.0f;

        // normalize
        for (int f = 0; f < 10; f++) {
            feat[f] = (feat[f] - feat_mean[f]) / feat_std[f];
        }

        // hidden layer
        for (int h = 0; h < H; h++) {
            float acc = b1[h];
            for (int f = 0; f < 10; f++) {
                acc += feat[f] * W1[f * H + h];
            }
            hidden[h] = acc > 0.0f ? acc : 0.0f;
        }

        // output layer
        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            for (int h = 0; h < H; h++) {
                acc += hidden[h] * W2[h * C + c];
            }
            logits[c] = acc;
        }

        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```