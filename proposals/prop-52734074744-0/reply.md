```hypothesis
Family: label-tsfeat (time-series handcrafted features + small MLP).
Why: The anomalies (spike, level shift, frequency change) manifest as distinct patterns in value/diff/diff2 statistics. 16 cheap features (mean, std, min, max, diff mean/std/max/spikes, diff2 std/max, autocorr lags 1-2, zero-crossings, energy, mean-abs, pos-frac) capture these better than per-byte embeddings. A 16→32→2 MLP adds minimal cost.
Failure: Dev accuracy ≤ 0.9695 (label-linear) or instructions/item > 100k.
```
```python
"""label-tsfeat: Time-series handcrafted features + 1-hidden-layer MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Features (16): mean, std, min, max, diff_mean, diff_std, diff_max_abs, diff_spike_count,
diff2_std, diff2_max_abs, autocorr1, autocorr2, diff_zero_cross, diff_energy, diff_mean_abs, diff_pos_frac.
Architecture: 16 -> H (ReLU) -> 2 (softmax). Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights: magic(0x54534631), n_feat=16, H, C=2; float32 feat_mean[16], feat_std[16], W1[16,H], b1[H], W2[H,2], b2[2]."""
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


def extract_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    feats = np.zeros((n, 16), dtype=np.float32)
    Xf = X.astype(np.float32)
    for i in range(n):
        x = Xf[i]
        diff = x[1:] - x[:-1]          # 63
        diff2 = diff[1:] - diff[:-1]   # 62
        x_std = x.std()
        d_std = diff.std()
        feats[i, 0] = x.mean()
        feats[i, 1] = x_std
        feats[i, 2] = x.min()
        feats[i, 3] = x.max()
        feats[i, 4] = diff.mean()
        feats[i, 5] = d_std
        feats[i, 6] = np.abs(diff).max()
        feats[i, 7] = (np.abs(diff) > 3 * d_std).sum() if d_std > 0 else 0
        feats[i, 8] = diff2.std()
        feats[i, 9] = np.abs(diff2).max()
        feats[i, 10] = np.corrcoef(x[:-1], x[1:])[0, 1] if x_std > 0 else 0.0
        feats[i, 11] = np.corrcoef(x[:-2], x[2:])[0, 1] if x_std > 0 and len(x) > 2 else 0.0
        feats[i, 12] = ((diff[:-1] * diff[1:]) < 0).sum()
        feats[i, 13] = (diff * diff).mean()
        feats[i, 14] = np.abs(diff).mean()
        feats[i, 15] = (diff > 0).mean()
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    F = extract_features(X)
    rng = np.random.default_rng(SEED)

    # Feature normalization (train statistics)
    feat_mean = F.mean(axis=0).astype(np.float32)
    feat_std = F.std(axis=0).astype(np.float32)
    feat_std[feat_std == 0] = 1.0
    Z = ((F - feat_mean) / feat_std).astype(np.float32)

    n, k = Z.shape
    assert k == 16

    # Init weights
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            h = np.maximum(z @ W1 + b1, 0)
            logits = h @ W2 + b2
            g = softmax_grad(logits, yy)
            gh = (g @ W2.T) * (h > 0)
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

    # Pack weights: magic, n_feat, H, C, feat_mean[16], feat_std[16], W1, b1, W2, b2
    magic = 0x54534631  # 'TSF1'
    out = struct.pack("<4i", magic, 16, H, C)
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
/* label-tsfeat inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: 1 byte class (0/1).
 * Weights format: magic(0x54534631), n_feat=16, H, C=2;
 *   float32 feat_mean[16], feat_std[16], W1[16,H], b1[H], W2[H,2], b2[2]. */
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
    if (nw < 16 || hd[0] != 0x54534631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_feat = hd[1], H = hd[2], C = hd[3];
    if (n_feat != 16 || C != 2 || H < 1 || H > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }

    long expected = 16L
        + 4L * n_feat * 2           // feat_mean, feat_std
        + 4L * n_feat * H           // W1
        + 4L * H                    // b1
        + 4L * H * C                // W2
        + 4L * C;                   // b2
    if (nw != 16 + expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, 16 + expected); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *feat_mean = p; p += n_feat;
    const float *feat_std  = p; p += n_feat;
    const float *W1 = p; p += n_feat * H;
    const float *b1 = p; p += H;
    const float *W2 = p; p += H * C;
    const float *b2 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16], z[16], h[256], logits[2];
    unsigned char rec[64];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Convert to float
        for (int j = 0; j < 64; j++) rec[j] = xi[j];

        // Feature extraction (matching train.py)
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)rec[j];
        float diff[63], diff2[62];
        for (int j = 0; j < 63; j++) diff[j] = xf[j+1] - xf[j];
        for (int j = 0; j < 62; j++) diff2[j] = diff[j+1] - diff[j];

        float x_mean = 0, x_std = 0, x_min = 255, x_max = 0;
        for (int j = 0; j < 64; j++) {
            x_mean += xf[j];
            if (xf[j] < x_min) x_min = xf[j];
            if (xf[j] > x_max) x_max = xf[j];
        }
        x_mean /= 64.0f;
        for (int j = 0; j < 64; j++) { float d = xf[j] - x_mean; x_std += d*d; }
        x_std = sqrtf(x_std / 64.0f);

        float d_mean = 0, d_std = 0, d_max_abs = 0;
        for (int j = 0; j < 63; j++) {
            d_mean += diff[j];
            float ad = fabsf(diff[j]);
            if (ad > d_max_abs) d_max_abs = ad;
        }
        d_mean /= 63.0f;
        for (int j = 0; j < 63; j++) { float d = diff[j] - d_mean; d_std += d*d; }
        d_std = sqrtf(d_std / 63.0f);

        int spike_count = 0;
        if (d_std > 0) {
            float thresh = 3.0f * d_std;
            for (int j = 0; j < 63; j++) if (fabsf(diff[j]) > thresh) spike_count++;
        }

        float d2_std = 0, d2_max_abs = 0;
        for (int j = 0; j < 62; j++) {
            float ad = fabsf(diff2[j]);
            if (ad > d2_max_abs) d2_max_abs = ad;
        }
        float d2_mean = 0;
        for (int j = 0; j < 62; j++) d2_mean += diff2[j];
        d2_mean /= 62.0f;
        for (int j = 0; j < 62; j++) { float d = diff2[j] - d2_mean; d2_std += d*d; }
        d2_std = sqrtf(d2_std / 62.0f);

        // Autocorr lag 1
        float ac1 = 0;
        if (x_std > 0) {
            float num = 0, den = 0;
            for (int j = 0; j < 63; j++) num += (xf[j] - x_mean) * (xf[j+1] - x_mean);
            den = 63.0f * x_std * x_std;
            ac1 = num / den;
        }
        // Autocorr lag 2
        float ac2 = 0;
        if (x_std > 0) {
            float num = 0, den = 0;
            for (int j = 0; j < 62; j++) num += (xf[j] - x_mean) * (xf[j+2] - x_mean);
            den = 62.0f * x_std * x_std;
            ac2 = num / den;
        }

        int zero_cross = 0;
        for (int j = 0; j < 62; j++) if (diff[j] * diff[j+1] < 0) zero_cross++;

        float d_energy = 0, d_mean_abs = 0, d_pos_frac = 0;
        for (int j = 0; j < 63; j++) {
            d_energy += diff[j] * diff[j];
            d_mean_abs += fabsf(diff[j]);
            if (diff[j] > 0) d_pos_frac++;
        }
        d_energy /= 63.0f;
        d_mean_abs /= 63.0f;
        d_pos_frac /= 63.0f;

        feat[0] = x_mean; feat[1] = x_std; feat[2] = x_min; feat[3] = x_max;
        feat[4] = d_mean; feat[5] = d_std; feat[6] = d_max_abs; feat[7] = (float)spike_count;
        feat[8] = d2_std; feat[9] = d2_max_abs; feat[10] = ac1; feat[11] = ac2;
        feat[12] = (float)zero_cross; feat[13] = d_energy; feat[14] = d_mean_abs; feat[15] = d_pos_frac;

        // Normalize
        for (int j = 0; j < 16; j++) z[j] = (feat[j] - feat_mean[j]) / feat_std[j];

        // Hidden layer
        for (int u = 0; u < H; u++) {
            float sum = b1[u];
            for (int j = 0; j < 16; j++) sum += z[j] * W1[j * H + u];
            h[u] = sum > 0 ? sum : 0;
        }

        // Output layer
        for (int c = 0; c < 2; c++) {
            float sum = b2[c];
            for (int u = 0; u < H; u++) sum += h[u] * W2[u * 2 + c];
            logits[c] = sum;
        }

        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```