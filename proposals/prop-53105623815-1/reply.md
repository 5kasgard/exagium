```hypothesis
Family: featmlp-anom (feature-based MLP for anomaly detection). Computes 8 handcrafted time-series features (mean, std, max 1st/2nd diff, level shift, zero-crossings, autocorr, derivative energy) then a tiny 8-unit ReLU MLP. Should capture spike, level-shift, and frequency-change anomalies better than raw linear. Failure would be dev accuracy ≤ label-linear (~0.97) or instruction count > 10k/item.
```

```python
"""featmlp-anom: feature MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Features (8): mean, std, max|Δ1|, max|Δ2|, mean_diff_halves, zero_crossings, autocorr_lag1, sum(Δ1^2).
MLP: 8 -> 8 ReLU -> 2 linear. Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights: magic 0x414E4F4D, n_feat, H, C; float32 feat_mean[8], feat_std[8], W1[H,8], b1[H], W2[C,H], b2[C]."""
import json, math, struct, sys

import numpy as np

H = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x414E4F4D  # 'ANOM'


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
    # 0: mean
    f[:, 0] = x.mean(axis=1)
    # 1: std
    f[:, 1] = x.std(axis=1)
    # first differences
    d1 = x[:, 1:] - x[:, :-1]  # (n,63)
    # 2: max abs first diff
    f[:, 2] = np.abs(d1).max(axis=1)
    # second differences
    d2 = d1[:, 1:] - d1[:, :-1]  # (n,62)
    # 3: max abs second diff
    f[:, 3] = np.abs(d2).max(axis=1)
    # 4: mean diff between first and second half
    f[:, 4] = x[:, :32].mean(axis=1) - x[:, 32:].mean(axis=1)
    # 5: zero crossings of centered signal
    centered = x - f[:, 0:1]
    signs = np.sign(centered)
    # avoid zeros: replace 0 with previous sign? but centered rarely exactly zero. Use signbit.
    # count sign changes where product < 0
    f[:, 5] = ((signs[:, 1:] * signs[:, :-1]) < 0).sum(axis=1).astype(np.float32)
    # 6: autocorrelation at lag 1
    num = (centered[:, 1:] * centered[:, :-1]).sum(axis=1)
    den = (centered * centered).sum(axis=1)
    f[:, 6] = np.where(den > 0, num / den, 0.0)
    # 7: sum of squared first differences (derivative energy)
    f[:, 7] = (d1 * d1).sum(axis=1)
    return f


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]

    # compute features
    F = compute_features(X)  # (n,8)
    # standardize
    feat_mean = F.mean(axis=0).astype(np.float32)
    feat_std = F.std(axis=0).astype(np.float32)
    feat_std[feat_std == 0] = 1.0
    Z = (F - feat_mean) / feat_std  # (n,8)
    k = Z.shape[1]  # 8

    rng = np.random.default_rng(SEED)
    # init weights
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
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
            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            # backprop
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(axis=0)
            gh = g @ W2.T
            gh[a <= 0] = 0.0  # ReLU mask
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
    out = struct.pack("<4i", MAGIC, k, H, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += params[0].astype("<f4").tobytes()  # W1 (k,H)
    out += params[1].astype("<f4").tobytes()  # b1 (H)
    out += params[2].astype("<f4").tobytes()  # W2 (H,C)
    out += params[3].astype("<f4").tobytes()  # b2 (C)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* featmlp-anom inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: one byte class (0/1). */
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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x414E4F4D) { fprintf(stderr, "bad magic\n"); return 3; }
    int n_feat = hd[1], H = hd[2], C = hd[3];
    if (n_feat != 8 || C != 2 || H != 8) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 16 + 4L * (n_feat * 2 + n_feat * H + H + H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *feat_mean = (const float *)(hd + 4);
    const float *feat_std  = feat_mean + n_feat;
    const float *W1 = feat_std + n_feat;
    const float *b1 = W1 + n_feat * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float feats[8];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // compute features
        float sum = 0.0f, sum2 = 0.0f;
        for (int j = 0; j < 64; j++) {
            float v = xi[j];
            sum += v;
            sum2 += v * v;
        }
        float mean = sum / 64.0f;
        float std = sqrtf(sum2 / 64.0f - mean * mean);
        feats[0] = mean;
        feats[1] = std;

        float max_d1 = 0.0f, max_d2 = 0.0f, sum_d1sq = 0.0f;
        float prev_d1 = xi[1] - xi[0];
        max_d1 = fabsf(prev_d1);
        sum_d1sq += prev_d1 * prev_d1;
        for (int j = 2; j < 64; j++) {
            float d1 = xi[j] - xi[j-1];
            float ad1 = fabsf(d1);
            if (ad1 > max_d1) max_d1 = ad1;
            sum_d1sq += d1 * d1;
            float d2 = d1 - prev_d1;
            float ad2 = fabsf(d2);
            if (ad2 > max_d2) max_d2 = ad2;
            prev_d1 = d1;
        }
        feats[2] = max_d1;
        feats[3] = max_d2;
        feats[7] = sum_d1sq;

        // mean diff halves
        float sum_first = 0.0f, sum_second = 0.0f;
        for (int j = 0; j < 32; j++) sum_first += xi[j];
        for (int j = 32; j < 64; j++) sum_second += xi[j];
        feats[4] = sum_first / 32.0f - sum_second / 32.0f;

        // zero crossings of centered
        int zc = 0;
        float prev_c = xi[0] - mean;
        for (int j = 1; j < 64; j++) {
            float c = xi[j] - mean;
            if (c * prev_c < 0.0f) zc++;
            prev_c = c;
        }
        feats[5] = (float)zc;

        // autocorrelation lag 1
        float num = 0.0f, den = 0.0f;
        prev_c = xi[0] - mean;
        den += prev_c * prev_c;
        for (int j = 1; j < 64; j++) {
            float c = xi[j] - mean;
            num += prev_c * c;
            den += c * c;
            prev_c = c;
        }
        feats[6] = (den > 0.0f) ? num / den : 0.0f;

        // standardize
        for (int f = 0; f < 8; f++) {
            feats[f] = (feats[f] - feat_mean[f]) / feat_std[f];
        }

        // hidden layer
        for (int h = 0; h < H; h++) {
            float acc = b1[h];
            for (int f = 0; f < 8; f++) acc += feats[f] * W1[f * H + h];
            hidden[h] = acc > 0.0f ? acc : 0.0f;
        }
        // output layer
        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            for (int h = 0; h < H; h++) acc += hidden[h] * W2[h * C + c];
            logits[c] = acc;
        }
        // argmax
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```