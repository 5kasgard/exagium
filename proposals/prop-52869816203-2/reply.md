```hypothesis
Family: featmlp (handcrafted temporal features + small MLP). The three anomaly types (spike, level shift, frequency change) produce distinct signatures in simple statistics: max first-difference (spike), half-window mean difference (level shift), autocorrelation and second-difference energy (frequency change). A 10-feature vector fed to a 16-unit ReLU MLP captures non-linear interactions missed by per-byte linear models, while inference stays ~3k instructions/item. If dev accuracy < 0.975 the feature set is insufficient.
```

```python
"""featmlp: handcrafted temporal features + 1-hidden-layer MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic(0x4D4C5031), n_feat(10), n_hidden(16), n_classes(2),
         feat_mean[10], feat_std[10], W1[10*16], b1[16], W2[16*2], b2[2] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
N_FEAT, N_HIDDEN = 10, 16
MAGIC = 0x4D4C5031  # "MLP1" little-endian


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(x_bytes):  # x_bytes: (64,) uint8 -> (10,) float32
    x = x_bytes.astype(np.float32) - 127.5  # center
    f = np.empty(N_FEAT, np.float32)
    diff1 = x[1:] - x[:-1]
    f[0] = np.max(np.abs(diff1))                          # max |1st diff| (spike)
    f[1] = x[32:].mean() - x[:32].mean()                  # half-window mean diff (level shift)
    xc = x - x.mean()
    denom = np.sum(xc * xc) + 1e-6
    f[2] = np.sum(xc[:-1] * xc[1:]) / denom               # autocorr lag 1
    f[3] = np.sum(xc[:-2] * xc[2:]) / denom               # autocorr lag 2
    f[4] = np.var(diff1)                                  # variance of 1st diff
    f[5] = x.max() - x.min()                              # range
    f[6] = x.mean()                                       # mean
    f[7] = x.std()                                        # std
    diff2 = x[2:] - 2 * x[1:-1] + x[:-2]
    f[8] = np.sum(np.abs(diff2))                          # sum |2nd diff| (freq change)
    f[9] = np.sum((diff1[:-1] * diff1[1:]) < 0)           # zero crossings of 1st diff
    return f


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Feature extraction
    feats = np.stack([compute_features(X_bytes[i]) for i in range(n)])
    feat_mean = feats.mean(axis=0).astype(np.float32)
    feat_std = (feats.std(axis=0) + 1e-6).astype(np.float32)
    feats = ((feats - feat_mean) / feat_std).astype(np.float32)

    # MLP init (He for ReLU)
    rng = np.random.default_rng(SEED)
    W1 = (rng.normal(0, math.sqrt(2.0 / N_FEAT), (N_FEAT, N_HIDDEN))).astype(np.float32)
    b1 = np.zeros(N_HIDDEN, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / N_HIDDEN), (N_HIDDEN, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yy = feats[idx], y[idx]

            # Forward
            h = xb @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = (probs / len(yy)).astype(np.float32)

            # Backward
            grad_W2 = h_relu.T @ grad_logits + L2 * W2
            grad_b2 = grad_logits.sum(axis=0)
            grad_h_relu = grad_logits @ W2.T
            grad_h = grad_h_relu * (h > 0)
            grad_W1 = xb.T @ grad_h + L2 * W1
            grad_b1 = grad_h.sum(axis=0)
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

    # Export weights
    out = struct.pack("<4i", MAGIC, N_FEAT, N_HIDDEN, C)
    out += feat_mean.tobytes() + feat_std.tobytes()
    out += W1.tobytes() + b1.tobytes() + W2.tobytes() + b2.tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* featmlp infer: ./infer weights.bin in.rec N
 * 10 handcrafted features from 64 bytes -> 16 ReLU -> 2 logits -> argmax class (0/1). */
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
    if (nw < 16 || hd[0] != 0x4D4C5031) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_feat = hd[1], n_hidden = hd[2], n_classes = hd[3];
    if (n_feat != 10 || n_hidden != 16 || n_classes != 2) { fprintf(stderr, "bad dims\n"); return 3; }

    long expected = 16L + 4L * (n_feat * 2 + n_feat * n_hidden + n_hidden + n_hidden * n_classes + n_classes);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *feat_mean = p; p += n_feat;
    const float *feat_std  = p; p += n_feat;
    const float *W1 = p; p += (long)n_feat * n_hidden;
    const float *b1 = p; p += n_hidden;
    const float *W2 = p; p += (long)n_hidden * n_classes;
    const float *b2 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[10], hidden[16], logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        /* Convert to centered float */
        float xs[64];
        for (int j = 0; j < 64; j++) xs[j] = (float)xi[j] - 127.5f;

        /* Feature 0: max |1st diff| */
        float max_abs_diff1 = 0.0f;
        for (int j = 0; j < 63; j++) {
            float d = fabsf(xs[j+1] - xs[j]);
            if (d > max_abs_diff1) max_abs_diff1 = d;
        }
        feat[0] = max_abs_diff1;

        /* Feature 1: half-window mean diff */
        float sum_first = 0.0f, sum_second = 0.0f;
        for (int j = 0; j < 32; j++) sum_first += xs[j];
        for (int j = 32; j < 64; j++) sum_second += xs[j];
        feat[1] = sum_second / 32.0f - sum_first / 32.0f;

        /* Mean for autocorr */
        float mean = 0.0f;
        for (int j = 0; j < 64; j++) mean += xs[j];
        mean /= 64.0f;

        /* Centered signal */
        float xc[64];
        for (int j = 0; j < 64; j++) xc[j] = xs[j] - mean;

        /* Denominator for autocorr */
        float denom = 0.0f;
        for (int j = 0; j < 64; j++) denom += xc[j] * xc[j];
        denom += 1e-6f;

        /* Feature 2: autocorr lag 1 */
        float ac1 = 0.0f;
        for (int j = 0; j < 63; j++) ac1 += xc[j] * xc[j+1];
        feat[2] = ac1 / denom;

        /* Feature 3: autocorr lag 2 */
        float ac2 = 0.0f;
        for (int j = 0; j < 62; j++) ac2 += xc[j] * xc[j+2];
        feat[3] = ac2 / denom;

        /* Feature 4: variance of 1st diff */
        float diff1[63], mean_diff1 = 0.0f;
        for (int j = 0; j < 63; j++) {
            diff1[j] = xs[j+1] - xs[j];
            mean_diff1 += diff1[j];
        }
        mean_diff1 /= 63.0f;
        float var_diff1 = 0.0f;
        for (int j = 0; j < 63; j++) {
            float d = diff1[j] - mean_diff1;
            var_diff1 += d * d;
        }
        feat[4] = var_diff1 / 63.0f;

        /* Feature 5: range */
        float minv = xs[0], maxv = xs[0];
        for (int j = 1; j < 64; j++) {
            if (xs[j] < minv) minv = xs[j];
            if (xs[j] > maxv) maxv = xs[j];
        }
        feat[5] = maxv - minv;

        /* Feature 6: mean (already have) */
        feat[6] = mean;

        /* Feature 7: std */
        float var = 0.0f;
        for (int j = 0; j < 64; j++) {
            float d = xs[j] - mean;
            var += d * d;
        }
        feat[7] = sqrtf(var / 64.0f);

        /* Feature 8: sum |2nd diff| */
        float sum_abs_diff2 = 0.0f;
        for (int j = 0; j < 62; j++) {
            float d2 = xs[j+2] - 2.0f * xs[j+1] + xs[j];
            sum_abs_diff2 += fabsf(d2);
        }
        feat[8] = sum_abs_diff2;

        /* Feature 9: zero crossings of 1st diff */
        int zc = 0;
        for (int j = 0; j < 62; j++) {
            if (diff1[j] * diff1[j+1] < 0.0f) zc++;
        }
        feat[9] = (float)zc;

        /* Normalize features */
        for (int f = 0; f < 10; f++) {
            feat[f] = (feat[f] - feat_mean[f]) / feat_std[f];
        }

        /* Hidden layer: ReLU(feat @ W1 + b1) */
        for (int h = 0; h < 16; h++) {
            float sum = b1[h];
            for (int f = 0; f < 10; f++) sum += feat[f] * W1[f * 16 + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        /* Output layer: hidden @ W2 + b2 */
        for (int c = 0; c < 2; c++) {
            float sum = b2[c];
            for (int h = 0; h < 16; h++) sum += hidden[h] * W2[h * 2 + c];
            logits[c] = sum;
        }

        /* Argmax (first max wins) */
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```