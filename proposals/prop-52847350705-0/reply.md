```hypothesis
Family: anomlp (anomaly MLP with handcrafted temporal features). The 64-byte windows are quantized sinusoids where anomalies (spike, level shift, frequency change) manifest as distinct patterns in 1st/2nd differences and local statistics. A small MLP on ~20 engineered features (difference stats, autocorrelations, subsampled raw values) captures these patterns better than per-byte linear models, while inference stays fast (O(64) feature extraction + small MLP). If dev accuracy ≤ 0.9695 (label-linear) or instructions/item > 10k, the approach fails.
```
```python
"""anomlp: MLP on handcrafted temporal features for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Features (21): mean, std, max/mean/std of 1st diff, max/mean/std of 2nd diff,
autocorr lag 1/2 of 1st diff, raw values at 8 evenly spaced positions.
MLP: 21 -> 32 ReLU -> 2 (softmax). Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Exports: magic 0x414E4D4C, F, H, C; float32 feat_mean[F], feat_std[F], W1[F*H], b1[H], W2[H*C], b2[C]."""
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


def compute_features(X):
    """X: (n, 64) uint8 -> (n, 21) float32"""
    n = X.shape[0]
    x = X.astype(np.float32)
    feats = np.zeros((n, 21), np.float32)
    # 0: mean, 1: std
    feats[:, 0] = x.mean(axis=1)
    feats[:, 1] = x.std(axis=1)
    # 1st differences (63)
    d1 = x[:, 1:] - x[:, :-1]
    # 2: max, 3: mean abs, 4: std of d1
    feats[:, 2] = np.max(d1, axis=1)
    feats[:, 3] = np.mean(np.abs(d1), axis=1)
    feats[:, 4] = np.std(d1, axis=1)
    # 2nd differences (62)
    d2 = d1[:, 1:] - d1[:, :-1]
    # 5: max, 6: mean abs, 7: std of d2
    feats[:, 5] = np.max(d2, axis=1)
    feats[:, 6] = np.mean(np.abs(d2), axis=1)
    feats[:, 7] = np.std(d2, axis=1)
    # autocorr of d1 at lag 1, 2
    d1_mean = d1.mean(axis=1, keepdims=True)
    d1_c = d1 - d1_mean
    var = np.mean(d1_c * d1_c, axis=1) + 1e-8
    # lag 1
    feats[:, 8] = np.mean(d1_c[:, 1:] * d1_c[:, :-1], axis=1) / var
    # lag 2
    feats[:, 9] = np.mean(d1_c[:, 2:] * d1_c[:, :-2], axis=1) / var
    # raw values at 8 positions: 0, 8, 16, 24, 32, 40, 48, 56
    for i, pos in enumerate([0, 8, 16, 24, 32, 40, 48, 56]):
        feats[:, 10 + i] = x[:, pos]
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert X.shape[1] == 64

    Z = compute_features(X)
    n, F = Z.shape

    # Normalize features
    feat_mean = Z.mean(axis=0)
    feat_std = Z.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    Z = (Z - feat_mean) / feat_std

    rng = np.random.default_rng(SEED)
    # MLP: F -> H -> C
    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # forward
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            g = softmax_grad(logits, yy)
            # backward
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(0)
            gh = g @ W2.T
            gh[a <= 0] = 0  # ReLU mask
            grad_W1 = z.T @ gh + L2 * W1
            grad_b1 = gh.sum(0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # magic, F, H, C
    out = struct.pack("<4i", 0x414E4D4C, F, H, C)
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
/* anomlp inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0/1).
 * Weights format: magic 0x414E4D4C, int32 F, H, C; float32 feat_mean[F], feat_std[F],
 *   W1[F*H], b1[H], W2[H*C], b2[C]. All little-endian. */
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
    if (nw < 16 || hd[0] != 0x414E4D4C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (F != 21 || H != 32 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (2L * F + (long)F * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *feat_mean = (const float *)(hd + 4);
    const float *feat_std  = feat_mean + F;
    const float *W1 = feat_std + F;
    const float *b1 = W1 + (long)F * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * F);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Compute 21 features
        // 0: mean, 1: std
        float sum = 0.0f, sum2 = 0.0f;
        for (int j = 0; j < 64; j++) {
            float v = xi[j];
            sum += v; sum2 += v * v;
        }
        float mean = sum / 64.0f;
        float variance = sum2 / 64.0f - mean * mean;
        float std = variance > 0 ? sqrtf(variance) : 1.0f;
        feat[0] = mean; feat[1] = std;

        // 1st differences
        float d1[63];
        float max_d1 = -1e9f, mean_abs_d1 = 0.0f, sum_d1 = 0.0f, sum2_d1 = 0.0f;
        for (int j = 0; j < 63; j++) {
            float d = xi[j + 1] - xi[j];
            d1[j] = d;
            if (d > max_d1) max_d1 = d;
            mean_abs_d1 += fabsf(d);
            sum_d1 += d;
            sum2_d1 += d * d;
        }
        mean_abs_d1 /= 63.0f;
        float mean_d1 = sum_d1 / 63.0f;
        float var_d1 = sum2_d1 / 63.0f - mean_d1 * mean_d1;
        float std_d1 = var_d1 > 0 ? sqrtf(var_d1) : 1.0f;
        feat[2] = max_d1; feat[3] = mean_abs_d1; feat[4] = std_d1;

        // 2nd differences
        float d2[62];
        float max_d2 = -1e9f, mean_abs_d2 = 0.0f, sum2_d2 = 0.0f;
        for (int j = 0; j < 62; j++) {
            float d = d1[j + 1] - d1[j];
            d2[j] = d;
            if (d > max_d2) max_d2 = d;
            mean_abs_d2 += fabsf(d);
            sum2_d2 += d * d;
        }
        mean_abs_d2 /= 62.0f;
        float var_d2 = sum2_d2 / 62.0f;
        float std_d2 = var_d2 > 0 ? sqrtf(var_d2) : 1.0f;
        feat[5] = max_d2; feat[6] = mean_abs_d2; feat[7] = std_d2;

        // Autocorr of d1 at lag 1, 2
        float ac1_num = 0.0f, ac2_num = 0.0f;
        for (int j = 0; j < 62; j++) {
            float c = d1[j] - mean_d1;
            ac1_num += c * (d1[j + 1] - mean_d1);
            if (j < 61) ac2_num += c * (d1[j + 2] - mean_d1);
        }
        float var1 = var_d1 * 63.0f;
        feat[8] = (var1 > 0) ? ac1_num / var1 : 0.0f;
        feat[9] = (var1 > 0) ? ac2_num / var1 : 0.0f;

        // Raw values at 8 positions
        int positions[8] = {0, 8, 16, 24, 32, 40, 48, 56};
        for (int p = 0; p < 8; p++) feat[10 + p] = xi[positions[p]];

        // Normalize features
        for (int f = 0; f < F; f++) feat[f] = (feat[f] - feat_mean[f]) / feat_std[f];

        // MLP forward: F -> H (ReLU) -> C
        for (int h = 0; h < H; h++) {
            float acc = b1[h];
            for (int f = 0; f < F; f++) acc += feat[f] * W1[(long)f * H + h];
            hidden[h] = acc > 0 ? acc : 0;
        }
        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            for (int h = 0; h < H; h++) acc += hidden[h] * W2[(long)h * C + c];
            logits[c] = acc;
        }

        // Argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```