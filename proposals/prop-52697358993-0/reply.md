```hypothesis
Family: spec-mlp (spectral + time-domain features with tiny MLP).
Why: The input is quantized noisy sinusoids; anomalies (spike, level shift, frequency change) have distinct spectral and temporal signatures. A 64-point DFT (33 magnitudes) plus 12 robust time-domain features captures these efficiently. A 45→32→2 MLP is far cheaper than per-byte tables (label-linear) and more inductive for this signal structure.
Failure signal: Dev accuracy ≤ label-linear (≈0.96) or instructions/item > 50k would show the feature set or MLP is mismatched.
```

```python
"""spec-mlp: spectral+time features + 2-layer MLP for anomaly detection on quantized sinusoids.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Weights format: magic SPEC, n_feat, n_hidden, n_classes; float32 mean[45], std[45], W1[45*32], b1[32], W2[32*2], b2[2]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
N_FEAT, N_HID, N_CLASS = 45, 32, 2  # 33 DFT mags + 12 time-domain
MAGIC = 0x53504543  # 'SPEC'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X_bytes):
    """X_bytes: (n, 64) uint8. Returns (n, 45) float32 features."""
    n = X_bytes.shape[0]
    # Centered float: byte - 127.5  (proportional to original signal x)
    x = X_bytes.astype(np.float32) - 127.5  # (n, 64)
    feats = np.empty((n, N_FEAT), dtype=np.float32)

    # --- 12 time-domain features ---
    # 0: mean, 1: std, 2: min, 3: max
    feats[:, 0] = x.mean(axis=1)
    feats[:, 1] = x.std(axis=1)
    feats[:, 2] = x.min(axis=1)
    feats[:, 3] = x.max(axis=1)

    # First differences
    diff1 = x[:, 1:] - x[:, :-1]  # (n, 63)
    feats[:, 4] = diff1.mean(axis=1)
    feats[:, 5] = diff1.std(axis=1)
    feats[:, 6] = np.abs(diff1).max(axis=1)

    # Second differences
    diff2 = diff1[:, 1:] - diff1[:, :-1]  # (n, 62)
    feats[:, 7] = diff2.mean(axis=1)
    feats[:, 8] = diff2.std(axis=1)

    # Zero-crossing rate on centered signal
    zc = ((x[:, 1:] * x[:, :-1]) < 0).sum(axis=1).astype(np.float32) / 63.0
    feats[:, 9] = zc

    # Level-shift: mean first half vs second half
    feats[:, 10] = x[:, :32].mean(axis=1) - x[:, 32:].mean(axis=1)

    # Relative spread: std first half / std second half
    std1 = x[:, :32].std(axis=1)
    std2 = x[:, 32:].std(axis=1) + 1e-6
    feats[:, 11] = std1 / std2

    # --- 33 DFT magnitudes (k=0..32) ---
    # Precompute DFT matrix (33 x 64) for real input: Re and Im
    # X[k] = sum_n x[n] * exp(-2j*pi*k*n/64)
    # We'll compute via matrix multiply for vectorization
    n_fft = 33
    k = np.arange(n_fft, dtype=np.float32).reshape(-1, 1)  # (33,1)
    n_idx = np.arange(64, dtype=np.float32).reshape(1, -1)  # (1,64)
    angle = -2.0 * np.pi * k * n_idx / 64.0
    cos_tbl = np.cos(angle).astype(np.float32)  # (33,64)
    sin_tbl = np.sin(angle).astype(np.float32)  # (33,64)
    # (n,64) @ (64,33) -> (n,33)
    re = x @ cos_tbl.T
    im = x @ sin_tbl.T
    mag = np.sqrt(re * re + im * im + 1e-12)
    feats[:, 12:] = mag

    return feats, cos_tbl, sin_tbl

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64 and card["classes"] == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Extract features (cos_tbl, sin_tbl are constant, not saved)
    Z, _, _ = extract_features(X_bytes)

    # Standardize features on training set
    f_mean = Z.mean(axis=0).astype(np.float32)
    f_std = Z.std(axis=0).astype(np.float32)
    f_std[f_std == 0] = 1.0
    Z = (Z - f_mean) / f_std

    # MLP init
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (N_FEAT, N_HID)) * math.sqrt(6.0 / N_FEAT)).astype(np.float32)
    b1 = np.zeros(N_HID, np.float32)
    W2 = (rng.uniform(-1, 1, (N_HID, N_CLASS)) * math.sqrt(6.0 / N_HID)).astype(np.float32)
    b2 = np.zeros(N_CLASS, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, y_idx):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_idx)), y_idx] -= 1.0
        return (probs / len(y_idx)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # Forward
            h = z @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2
            # Backward
            g = softmax_grad(logits, yy)
            grad_W2 = h_relu.T @ g + L2 * W2
            grad_b2 = g.sum(axis=0)
            gh = g @ W2.T
            gh[h <= 0] = 0  # ReLU mask
            grad_W1 = z.T @ gh + L2 * W1
            grad_b1 = gh.sum(axis=0)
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

    # Pack weights.bin
    # magic, n_feat, n_hidden, n_class
    out = struct.pack("<4i", MAGIC, N_FEAT, N_HID, N_CLASS)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* spec-mlp inference: ./infer weights.bin in.rec N
 * Input: 64-byte records (quantized sinusoid). Output: 1-byte class (0/1).
 * Weights: magic SPEC, n_feat, n_hidden, n_class; float32 mean[45], std[45], W1[45*32], b1[32], W2[32*2], b2[2].
 * Features: 33 DFT mags (k=0..32) + 12 time-domain stats. All computed in float32. */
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

/* Precomputed DFT tables for 64-point real input, 33 bins (k=0..32).
 * cos_tbl[k][n] = cos(-2*pi*k*n/64), sin_tbl[k][n] = sin(-2*pi*k*n/64) */
static void init_dft_tables(float cos_tbl[33][64], float sin_tbl[33][64]) {
    for (int k = 0; k < 33; k++) {
        for (int n = 0; n < 64; n++) {
            double angle = -2.0 * M_PI * k * n / 64.0;
            cos_tbl[k][n] = (float)cos(angle);
            sin_tbl[k][n] = (float)sin(angle);
        }
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;

    /* Load weights */
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x53504543) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_feat = (int)hd[1], n_hid = (int)hd[2], n_class = (int)hd[3];
    if (n_feat != 45 || n_hid != 32 || n_class != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expect = 16L + 4L * (2L * n_feat + (long)n_feat * n_hid + n_hid + (long)n_hid * n_class + n_class);
    if (nw != expect) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expect); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *f_mean = p; p += n_feat;
    const float *f_std  = p; p += n_feat;
    const float *W1 = p; p += (long)n_feat * n_hid;
    const float *b1 = p; p += n_hid;
    const float *W2 = p; p += (long)n_hid * n_class;
    const float *b2 = p;

    /* Load input records */
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    /* Precompute DFT tables */
    float cos_tbl[33][64], sin_tbl[33][64];
    init_dft_tables(cos_tbl, sin_tbl);

    /* Buffers */
    float xf[64];          // centered input
    float feat[45];        // features
    float hidden[32];      // hidden layer
    float logits[2];       // output logits

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        /* Convert to centered float: byte - 127.5 */
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j] - 127.5f;

        /* --- 12 time-domain features --- */
        float sum = 0, sum2 = 0, minv = xf[0], maxv = xf[0];
        for (int j = 0; j < 64; j++) {
            float v = xf[j];
            sum += v; sum2 += v * v;
            if (v < minv) minv = v;
            if (v > maxv) maxv = v;
        }
        float mean = sum / 64.0f;
        float std = sqrtf(sum2 / 64.0f - mean * mean);
        feat[0] = mean; feat[1] = std; feat[2] = minv; feat[3] = maxv;

        /* First differences */
        float d1_sum = 0, d1_sum2 = 0, d1_maxabs = 0;
        float prev = xf[0];
        for (int j = 1; j < 64; j++) {
            float d = xf[j] - prev; prev = xf[j];
            d1_sum += d; d1_sum2 += d * d;
            float ad = fabsf(d); if (ad > d1_maxabs) d1_maxabs = ad;
        }
        feat[4] = d1_sum / 63.0f;
        feat[5] = sqrtf(d1_sum2 / 63.0f - feat[4] * feat[4]);
        feat[6] = d1_maxabs;

        /* Second differences */
        float d2_sum = 0, d2_sum2 = 0;
        prev = xf[1] - xf[0];
        for (int j = 2; j < 64; j++) {
            float d1 = xf[j] - xf[j - 1];
            float d2 = d1 - prev; prev = d1;
            d2_sum += d2; d2_sum2 += d2 * d2;
        }
        feat[7] = d2_sum / 62.0f;
        feat[8] = sqrtf(d2_sum2 / 62.0f - feat[7] * feat[7]);

        /* Zero-crossing rate */
        int zc = 0;
        for (int j = 1; j < 64; j++) if (xf[j] * xf[j - 1] < 0) zc++;
        feat[9] = (float)zc / 63.0f;

        /* Level shift: mean first half - mean second half */
        float sum_h1 = 0, sum_h2 = 0, sum2_h1 = 0, sum2_h2 = 0;
        for (int j = 0; j < 32; j++) { sum_h1 += xf[j]; sum2_h1 += xf[j] * xf[j]; }
        for (int j = 32; j < 64; j++) { sum_h2 += xf[j]; sum2_h2 += xf[j] * xf[j]; }
        feat[10] = sum_h1 / 32.0f - sum_h2 / 32.0f;
        float std_h1 = sqrtf(sum2_h1 / 32.0f - (sum_h1 / 32.0f) * (sum_h1 / 32.0f));
        float std_h2 = sqrtf(sum2_h2 / 32.0f - (sum_h2 / 32.0f) * (sum_h2 / 32.0f)) + 1e-6f;
        feat[11] = std_h1 / std_h2;

        /* --- 33 DFT magnitudes --- */
        for (int kbin = 0; kbin < 33; kbin++) {
            float re = 0, im = 0;
            const float *ct = cos_tbl[kbin];
            const float *st = sin_tbl[kbin];
            for (int j = 0; j < 64; j++) {
                re += xf[j] * ct[j];
                im += xf[j] * st[j];
            }
            feat[12 + kbin] = sqrtf(re * re + im * im + 1e-12f);
        }

        /* Normalize features */
        for (int j = 0; j < 45; j++) feat[j] = (feat[j] - f_mean[j]) / f_std[j];

        /* MLP forward: 45 -> 32 (ReLU) -> 2 */
        for (int h = 0; h < 32; h++) {
            float acc = b1[h];
            const float *w = W1 + (long)h;  // column-major? No, W1 is (45,32) row-major: W1[in, hid]
            // Actually W1[in, hid] stored row-major: index = in*32 + hid
            for (int j = 0; j < 45; j++) acc += feat[j] * W1[j * 32 + h];
            hidden[h] = acc > 0 ? acc : 0;
        }
        for (int c = 0; c < 2; c++) {
            float acc = b2[c];
            for (int h = 0; h < 32; h++) acc += hidden[h] * W2[h * 2 + c];
            logits[c] = acc;
        }

        /* Argmax (first max wins) */
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```