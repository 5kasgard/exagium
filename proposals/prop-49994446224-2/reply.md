```hypothesis
Family: label-diff (logistic regression on temporal differences).
Why: Anomalies (spikes, level shifts, frequency changes) manifest as sharp changes in 1st/2nd differences; raw bytes are noisy sinusoids where anomalies are subtle. A linear model on 128 difference features (63 1st-diff, 62 2nd-diff, 3 global stats) captures these directly, beating per-byte linear on accuracy with similar CPU cost (≈256 FLOPs/item).
Failure: If dev accuracy ≤ label-linear baseline, the feature set is insufficient or overfits.
```

```python
"""label-diff: logistic regression on temporal differences for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Weights format: magic(0x44494646), n_feat, n_class, mean[n_feat], std[n_feat], W[n_feat][n_class], b[n_class] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x44494646  # 'DIFF'
N_FEAT = 128  # 63 diff1 + 62 diff2 + 3 global


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X_bytes):
    """X_bytes: (n, 64) uint8 -> (n, 128) float32 features."""
    n = X_bytes.shape[0]
    X = X_bytes.astype(np.int16)  # 0..255
    # 1st differences (63)
    diff1 = X[:, 1:] - X[:, :-1]  # (n, 63)
    # 2nd differences (62)
    diff2 = diff1[:, 1:] - diff1[:, :-1]  # (n, 62)
    # Global stats on diff1 (3)
    abs_diff1 = np.abs(diff1).astype(np.float32)
    max_abs = abs_diff1.max(axis=1, keepdims=True)
    mean_abs = abs_diff1.mean(axis=1, keepdims=True)
    # zero crossings: sign changes in diff1
    signs = np.sign(diff1.astype(np.float32))
    zero_cross = ((signs[:, 1:] * signs[:, :-1]) < 0).sum(axis=1, keepdims=True).astype(np.float32)
    # Concatenate
    feats = np.concatenate([diff1, diff2, max_abs, mean_abs, zero_cross], axis=1).astype(np.float32)
    assert feats.shape == (n, N_FEAT)
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2
    assert X_bytes.shape[1] == 64

    rng = np.random.default_rng(SEED)
    # Extract features
    Z = extract_features(X_bytes)
    n, k = Z.shape
    assert k == N_FEAT

    # Standardize features on training set
    feat_mean = Z.mean(axis=0).astype(np.float32)
    feat_std = Z.std(axis=0).astype(np.float32)
    feat_std[feat_std == 0] = 1.0
    Z = (Z - feat_mean) / feat_std

    # Logistic regression weights
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # Softmax gradient
            scores = z @ W + b
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            # Gradients
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    out = struct.pack("<3i", MAGIC, N_FEAT, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-diff infer: ./infer weights.bin in.rec N
 * Computes 128 temporal-difference features from 64-byte window, standardizes, linear score, argmax. */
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
    uint32_t k = buf[*pos] | (buf[*pos + 1] << 8) | (buf[*pos + 2] << 16) | ((uint32_t)buf[*pos + 3] << 24);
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
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x44494646) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_feat = hd[1], n_class = hd[2];
    if (n_feat != 128 || n_class != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 12 + (size_t)n_feat * 4 * 2 + (size_t)n_feat * n_class * 4 + (size_t)n_class * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *feat_mean = (const float *)(wb + 12);
    const float *feat_std = feat_mean + n_feat;
    const float *W = feat_std + n_feat;
    const float *b = W + (size_t)n_feat * n_class;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * n_feat);
    float *scores = malloc(sizeof(float) * n_class);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        /* Convert to int16 for differences */
        int16_t x16[64];
        for (int j = 0; j < 64; j++) x16[j] = xi[j];

        int fidx = 0;
        /* 1st differences (63) */
        for (int j = 0; j < 63; j++) feat[fidx++] = (float)(x16[j+1] - x16[j]);
        /* 2nd differences (62) */
        for (int j = 0; j < 62; j++) feat[fidx++] = (float)((x16[j+2] - x16[j+1]) - (x16[j+1] - x16[j]));
        /* Global stats on 1st diff */
        float max_abs = 0.0f, sum_abs = 0.0f;
        int16_t prev_diff = x16[1] - x16[0];
        int zero_cross = 0;
        for (int j = 0; j < 63; j++) {
            int16_t d = x16[j+1] - x16[j];
            float ad = fabsf((float)d);
            if (ad > max_abs) max_abs = ad;
            sum_abs += ad;
            if (j > 0 && ((int)d * (int)prev_diff) < 0) zero_cross++;
            prev_diff = d;
        }
        feat[fidx++] = max_abs;
        feat[fidx++] = sum_abs / 63.0f;
        feat[fidx++] = (float)zero_cross;

        /* Standardize and linear score */
        for (int c = 0; c < n_class; c++) scores[c] = b[c];
        for (int j = 0; j < n_feat; j++) {
            float z = (feat[j] - feat_mean[j]) / feat_std[j];
            for (int c = 0; c < n_class; c++) scores[c] += z * W[(size_t)j * n_class + c];
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```