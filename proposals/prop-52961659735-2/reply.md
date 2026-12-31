```hypothesis
Family: label-featmlp (feature-based MLP on handcrafted sinusoid statistics).
Why: The anomalies (spike, level shift, frequency change) manifest in simple statistics: mean, variance, max diff, autocorrelation, and low-frequency DFT magnitudes. A tiny MLP on 10 such features captures non-linear interactions that per-byte linear models miss, while inference cost is ~200 FLOPs/item (vs ~128 adds for label-linear but with far better accuracy).
Failure signal: If dev accuracy ≤ label-linear, the features are insufficient or the MLP overfits; we would need richer features or a different architecture.
```

```python
"""label-featmlp: MLP on 10 handcrafted features for 64-sample quantized sinusoids.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Features: mean, var, range, mean|diff1|, max|diff1|, acf1, |DFT| bins 1-4.
MLP: 10 -> 16 ReLU -> 2 softmax. Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights: magic 0x46454154, n_feat, H, C; float32 feat_mean[10], feat_std[10], W1[10*16], b1[16], W2[16*2], b2[2]."""
import json, math, struct, sys

import numpy as np

HIDDEN = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x46454154  # 'FEAT'
N_FEAT = 10


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dequantize(bytes_arr):
    # (x/255)*8 - 4  -> float32
    return (bytes_arr.astype(np.float32) * (8.0 / 255.0) - 4.0)


def compute_features(x):  # x: (64,) float32 dequantized
    mean = x.mean()
    var = x.var()
    rng = x.max() - x.min()
    diff1 = np.diff(x)
    mean_abs_diff1 = np.abs(diff1).mean()
    max_abs_diff1 = np.abs(diff1).max()
    xc = x - mean
    denom = np.sum(xc * xc) + 1e-8
    acf1 = np.sum(xc[:-1] * xc[1:]) / denom
    N = 64
    dft_mags = []
    for k in range(1, 5):
        cos = np.cos(2 * np.pi * k * np.arange(N) / N)
        sin = np.sin(2 * np.pi * k * np.arange(N) / N)
        re = np.dot(x, cos)
        im = np.dot(x, sin)
        dft_mags.append(np.sqrt(re * re + im * im))
    return np.array([mean, var, rng, mean_abs_diff1, max_abs_diff1, acf1] + dft_mags, dtype=np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    train_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = train_bytes.shape[0]

    # Compute features for all training windows
    feats = np.zeros((n, N_FEAT), dtype=np.float32)
    for i in range(n):
        feats[i] = compute_features(dequantize(train_bytes[i]))

    # Normalize features
    feat_mean = feats.mean(axis=0)
    feat_std = feats.std(axis=0) + 1e-8
    feats_norm = (feats - feat_mean) / feat_std

    # MLP initialization
    rng = np.random.default_rng(SEED)
    k = N_FEAT
    W1 = (rng.uniform(-1, 1, (k, HIDDEN)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(HIDDEN, np.float32)
    W2 = (rng.uniform(-1, 1, (HIDDEN, C)) * math.sqrt(6.0 / HIDDEN)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = feats_norm[idx], y[idx]

            def softmax_grad(logits):
                logits = logits - logits.max(axis=1, keepdims=True)
                exp = np.exp(logits)
                probs = exp / exp.sum(axis=1, keepdims=True)
                probs[np.arange(len(yy)), yy] -= 1.0
                return (probs / len(yy)).astype(np.float32)

            # Forward
            h_pre = z @ W1 + b1
            h = np.maximum(h_pre, 0)
            logits = h @ W2 + b2
            g = softmax_grad(logits)

            # Backward
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(0)
            gh = (g @ W2.T) * (h_pre > 0)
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
    out = struct.pack("<4i", MAGIC, N_FEAT, HIDDEN, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += params[0].astype("<f4").tobytes()  # W1
    out += params[1].astype("<f4").tobytes()  # b1
    out += params[2].astype("<f4").tobytes()  # W2
    out += params[3].astype("<f4").tobytes()  # b2
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featmlp inference: ./infer weights.bin in.rec N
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
    if (nw < 16 || hd[0] != 0x46454154) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_feat = hd[1], H = hd[2], C = hd[3];
    if (n_feat != 10 || H != 16 || C != 2) { fprintf(stderr, "unexpected architecture\n"); return 3; }
    long expected = 16 + 4L * (2 * n_feat + n_feat * H + H + H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *feat_mean = (const float *)(hd + 4);
    const float *feat_std  = feat_mean + n_feat;
    const float *W1 = feat_std + n_feat;
    const float *b1 = W1 + n_feat * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[10], hidden[16], logits[2];
    float xf[64], diff1[63];

    // Precompute cos/sin for DFT bins 1..4
    float cos_tbl[4][64], sin_tbl[4][64];
    for (int k = 1; k <= 4; k++) {
        for (int i = 0; i < 64; i++) {
            float ang = 2.0f * M_PI * k * i / 64.0f;
            cos_tbl[k-1][i] = cosf(ang);
            sin_tbl[k-1][i] = sinf(ang);
        }
    }

    for (long rec_idx = 0; rec_idx < N; rec_idx++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", rec_idx, k); return 3; }

        // Dequantize
        float sum = 0.0f, sum_sq = 0.0f;
        float minv = 1e9f, maxv = -1e9f;
        for (int i = 0; i < 64; i++) {
            float v = xi[i] * (8.0f / 255.0f) - 4.0f;
            xf[i] = v;
            sum += v;
            sum_sq += v * v;
            if (v < minv) minv = v;
            if (v > maxv) maxv = v;
        }
        float mean = sum / 64.0f;
        float var = sum_sq / 64.0f - mean * mean;
        if (var < 0) var = 0;
        float range = maxv - minv;

        // First differences
        float mean_abs_diff1 = 0.0f, max_abs_diff1 = 0.0f;
        for (int i = 0; i < 63; i++) {
            float d = xf[i+1] - xf[i];
            diff1[i] = d;
            float ad = fabsf(d);
            mean_abs_diff1 += ad;
            if (ad > max_abs_diff1) max_abs_diff1 = ad;
        }
        mean_abs_diff1 /= 63.0f;

        // Autocorrelation lag 1
        float xc[64];
        for (int i = 0; i < 64; i++) xc[i] = xf[i] - mean;
        float num = 0.0f, den = 0.0f;
        for (int i = 0; i < 64; i++) den += xc[i] * xc[i];
        for (int i = 0; i < 63; i++) num += xc[i] * xc[i+1];
        float acf1 = (den > 1e-8f) ? num / den : 0.0f;

        // DFT magnitudes bins 1..4
        float dft_mags[4];
        for (int b = 0; b < 4; b++) {
            float re = 0.0f, im = 0.0f;
            for (int i = 0; i < 64; i++) {
                re += xf[i] * cos_tbl[b][i];
                im += xf[i] * sin_tbl[b][i];
            }
            dft_mags[b] = sqrtf(re*re + im*im);
        }

        // Pack features
        feat[0] = mean; feat[1] = var; feat[2] = range;
        feat[3] = mean_abs_diff1; feat[4] = max_abs_diff1; feat[5] = acf1;
        for (int b = 0; b < 4; b++) feat[6+b] = dft_mags[b];

        // Normalize
        for (int j = 0; j < n_feat; j++) {
            feat[j] = (feat[j] - feat_mean[j]) / feat_std[j];
        }

        // MLP forward: hidden layer
        for (int h = 0; h < H; h++) {
            float acc = b1[h];
            for (int j = 0; j < n_feat; j++) acc += feat[j] * W1[j * H + h];
            hidden[h] = acc > 0.0f ? acc : 0.0f;
        }
        // Output layer
        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            for (int h = 0; h < H; h++) acc += hidden[h] * W2[h * C + c];
            logits[c] = acc;
        }
        // Argmax
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```