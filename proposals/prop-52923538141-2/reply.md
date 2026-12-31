```hypothesis
Family: tsfmlp (Time Series Feature MLP). Hand-crafted statistical features (35 dims) capturing spikes, level shifts, and frequency changes feed a small 35→32→2 MLP. Why: Anomalies are localized deviations from sinusoidal structure; raw bytes dilute signal across 64 positions. Features expose derivatives, rolling stats, autocorrelation, and multi-scale summaries directly. A small MLP adds non-linearity over linear baselines (featlog 0.9795) while staying inference-cheap (~3k ops). Failure mode: If features miss the discriminative signature or MLP overfits the 4000 train samples, accuracy stays ≤0.97.
```

```python
"""tsfmlp: Statistical time-series features + 1-hidden-layer MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Features (35): basic stats, diff/diff2 stats, rolling mean/std (win=8), peak count,
autocorr at lags 1,2,4,8,16, zero-crossing rates, energy ratio, downsampled stats (2,4,8).
MLP: 35 -> 32 ReLU -> 2 softmax. Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights: magic 0x5453464D, n_feat, n_hid, n_cls; float32 feat_mean[35], feat_std[35],
W1[35*32], b1[32], W2[32*2], b2[2] (little-endian)."""
import json, math, struct, sys

import numpy as np

N_HIDDEN = 32
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
N_FEAT = 35
N_CLS = 2
MAGIC = 0x5453464D  # 'TSFM'


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, N_FEAT), dtype=np.float32)
    x = X.astype(np.float32)  # 0..255
    # 0-3: basic stats
    f[:, 0] = x.mean(axis=1)
    f[:, 1] = x.std(axis=1)
    f[:, 2] = x.min(axis=1)
    f[:, 3] = x.max(axis=1)
    # first differences (63)
    diff = x[:, 1:] - x[:, :-1]
    f[:, 4] = diff.mean(axis=1)
    f[:, 5] = diff.std(axis=1)
    f[:, 6] = diff.max(axis=1)
    f[:, 7] = diff.min(axis=1)
    dm, ds = f[:, 4:5], f[:, 5:6] + 1e-8
    f[:, 8] = ((diff - dm)**3).mean(axis=1) / ds**3  # skew
    f[:, 9] = ((diff - dm)**4).mean(axis=1) / ds**4 - 3.0  # kurtosis
    # second differences (62)
    diff2 = diff[:, 1:] - diff[:, :-1]
    f[:, 10] = diff2.mean(axis=1)
    f[:, 11] = diff2.std(axis=1)
    f[:, 12] = diff2.max(axis=1)
    f[:, 13] = diff2.min(axis=1)
    # rolling mean/std window=8 (57 positions)
    roll_mean = np.zeros((n, 57), dtype=np.float32)
    roll_std = np.zeros((n, 57), dtype=np.float32)
    for i in range(57):
        w = x[:, i:i+8]
        roll_mean[:, i] = w.mean(axis=1)
        roll_std[:, i] = w.std(axis=1)
    f[:, 14] = roll_mean.mean(axis=1)
    f[:, 15] = roll_mean.std(axis=1)
    f[:, 16] = roll_mean.max(axis=1)
    f[:, 17] = roll_mean.min(axis=1)
    f[:, 18] = roll_std.mean(axis=1)
    f[:, 19] = roll_std.max(axis=1)
    # peak count: |x[4:60] - roll_mean| > 3*roll_std (56 points)
    peaks = np.sum(np.abs(x[:, 4:60] - roll_mean[:, :56]) > 3.0 * roll_std[:, :56], axis=1)
    f[:, 20] = peaks.astype(np.float32)
    # autocorrelation at lags 1,2,4,8,16
    xc = x - x.mean(axis=1, keepdims=True)
    for idx, lag in enumerate([1, 2, 4, 8, 16]):
        if lag < 64:
            num = (xc[:, :-lag] * xc[:, lag:]).sum(axis=1)
            den = (xc**2).sum(axis=1) + 1e-8
            f[:, 21+idx] = num / den
        else:
            f[:, 21+idx] = 0.0
    # zero-crossing rates
    f[:, 26] = np.sum((xc[:, :-1] * xc[:, 1:]) < 0, axis=1).astype(np.float32)
    f[:, 27] = np.sum((diff[:, :-1] * diff[:, 1:]) < 0, axis=1).astype(np.float32)
    # energy ratio
    f[:, 28] = (diff**2).sum(axis=1) / ((x**2).sum(axis=1) + 1e-8)
    # downsampled stats at strides 2,4,8
    for idx, stride in enumerate([2, 4, 8]):
        xs = x[:, ::stride]
        f[:, 29 + 2*idx] = xs.mean(axis=1)
        f[:, 29 + 2*idx + 1] = xs.std(axis=1)
    return f


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    F = extract_features(X)  # (n, 35)
    # normalize features
    feat_mean = F.mean(axis=0).astype(np.float32)
    feat_std = F.std(axis=0).astype(np.float32)
    feat_std[feat_std == 0] = 1.0
    Z = ((F - feat_mean) / feat_std).astype(np.float32)

    # MLP init
    k, h, c = N_FEAT, N_HIDDEN, N_CLS
    W1 = (rng.uniform(-1, 1, (k, h)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(h, np.float32)
    W2 = (rng.uniform(-1, 1, (h, c)) * math.sqrt(6.0 / h)).astype(np.float32)
    b2 = np.zeros(c, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, y_idx):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_idx)), y_idx] -= 1.0
        return (probs / len(y_idx)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # forward
            a1 = z @ W1 + b1
            h1 = np.maximum(a1, 0)
            logits = h1 @ W2 + b2
            g = softmax_grad(logits, yy)
            # backward
            grad_W2 = h1.T @ g + L2 * W2
            grad_b2 = g.sum(axis=0)
            gh = g @ W2.T
            gh[a1 <= 0] = 0.0
            grad_W1 = z.T @ gh + L2 * W1
            grad_b1 = gh.sum(axis=0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9**t)
                v_hat = v / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    out = struct.pack("<4I", MAGIC, N_FEAT, N_HIDDEN, N_CLS)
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
/* tsfmlp inference: ./infer weights.bin in.rec N
 * Computes 35 statistical features from 64-byte window, normalizes, runs 35->32->2 MLP.
 * Output: one byte per record (class index 0 or 1). */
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
    uint32_t k = buf[*pos] | (buf[*pos+1]<<8) | (buf[*pos+2]<<16) | ((uint32_t)buf[*pos+3]<<24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

/* compute 35 features from 64 uint8 samples (0..255) into float[35] */
static void compute_features(const unsigned char *x, float *feat) {
    float xf[64];
    for (int i = 0; i < 64; i++) xf[i] = (float)x[i];

    // 0-3: mean, std, min, max
    float sum = 0, minv = 255, maxv = 0;
    for (int i = 0; i < 64; i++) { sum += xf[i]; if (xf[i] < minv) minv = xf[i]; if (xf[i] > maxv) maxv = xf[i]; }
    float mean = sum / 64.0f;
    float var = 0;
    for (int i = 0; i < 64; i++) { float d = xf[i] - mean; var += d*d; }
    float std = sqrtf(var / 64.0f);
    feat[0] = mean; feat[1] = std; feat[2] = minv; feat[3] = maxv;

    // diff (63)
    float diff[63];
    for (int i = 0; i < 63; i++) diff[i] = xf[i+1] - xf[i];
    float dsum = 0, dmin = 1e9, dmax = -1e9;
    for (int i = 0; i < 63; i++) { dsum += diff[i]; if (diff[i] < dmin) dmin = diff[i]; if (diff[i] > dmax) dmax = diff[i]; }
    float dmean = dsum / 63.0f;
    float dvar = 0;
    for (int i = 0; i < 63; i++) { float d = diff[i] - dmean; dvar += d*d; }
    float dstd = sqrtf(dvar / 63.0f) + 1e-8f;
    feat[4] = dmean; feat[5] = dstd; feat[6] = dmax; feat[7] = dmin;
    // skew, kurtosis
    float skew = 0, kurt = 0;
    for (int i = 0; i < 63; i++) { float z = (diff[i] - dmean) / dstd; skew += z*z*z; kurt += z*z*z*z; }
    feat[8] = skew / 63.0f;
    feat[9] = kurt / 63.0f - 3.0f;

    // diff2 (62)
    float diff2[62];
    for (int i = 0; i < 62; i++) diff2[i] = diff[i+1] - diff[i];
    float d2sum = 0, d2min = 1e9, d2max = -1e9;
    for (int i = 0; i < 62; i++) { d2sum += diff2[i]; if (diff2[i] < d2min) d2min = diff2[i]; if (diff2[i] > d2max) d2max = diff2[i]; }
    float d2mean = d2sum / 62.0f;
    float d2var = 0;
    for (int i = 0; i < 62; i++) { float d = diff2[i] - d2mean; d2var += d*d; }
    float d2std = sqrtf(d2var / 62.0f);
    feat[10] = d2mean; feat[11] = d2std; feat[12] = d2max; feat[13] = d2min;

    // rolling mean/std window=8 (57 positions)
    float roll_mean[57], roll_std[57];
    for (int i = 0; i < 57; i++) {
        float s = 0;
        for (int j = 0; j < 8; j++) s += xf[i+j];
        float m = s / 8.0f;
        roll_mean[i] = m;
        float v = 0;
        for (int j = 0; j < 8; j++) { float d = xf[i+j] - m; v += d*d; }
        roll_std[i] = sqrtf(v / 8.0f);
    }
    float rm_sum = 0, rm_min = 1e9, rm_max = -1e9, rs_sum = 0, rs_max = -1e9;
    for (int i = 0; i < 57; i++) {
        rm_sum += roll_mean[i];
        if (roll_mean[i] < rm_min) rm_min = roll_mean[i];
        if (roll_mean[i] > rm_max) rm_max = roll_mean[i];
        rs_sum += roll_std[i];
        if (roll_std[i] > rs_max) rs_max = roll_std[i];
    }
    feat[14] = rm_sum / 57.0f;
    float rm_var = 0;
    for (int i = 0; i < 57; i++) { float d = roll_mean[i] - feat[14]; rm_var += d*d; }
    feat[15] = sqrtf(rm_var / 57.0f);
    feat[16] = rm_max; feat[17] = rm_min;
    feat[18] = rs_sum / 57.0f; feat[19] = rs_max;

    // peak count: |x[4:60] - roll_mean[0:56]| > 3*roll_std[0:56]
    int peaks = 0;
    for (int i = 0; i < 56; i++) {
        float dev = fabsf(xf[i+4] - roll_mean[i]);
        if (dev > 3.0f * roll_std[i]) peaks++;
    }
    feat[20] = (float)peaks;

    // autocorrelation at lags 1,2,4,8,16
    float xc[64];
    for (int i = 0; i < 64; i++) xc[i] = xf[i] - mean;
    float denom = 0;
    for (int i = 0; i < 64; i++) denom += xc[i]*xc[i];
    denom += 1e-8f;
    int lags[5] = {1,2,4,8,16};
    for (int li = 0; li < 5; li++) {
        int lag = lags[li];
        float num = 0;
        for (int i = 0; i < 64 - lag; i++) num += xc[i] * xc[i+lag];
        feat[21+li] = num / denom;
    }

    // zero-crossing rates
    int zc_sig = 0, zc_diff = 0;
    for (int i = 0; i < 63; i++) if (xc[i] * xc[i+1] < 0) zc_sig++;
    for (int i = 0; i < 62; i++) if (diff[i] * diff[i+1] < 0) zc_diff++;
    feat[26] = (float)zc_sig; feat[27] = (float)zc_diff;

    // energy ratio
    float num_e = 0, den_e = 0;
    for (int i = 0; i < 63; i++) num_e += diff[i]*diff[i];
    for (int i = 0; i < 64; i++) den_e += xf[i]*xf[i];
    feat[28] = num_e / (den_e + 1e-8f);

    // downsampled stats stride 2,4,8
    int strides[3] = {2,4,8};
    for (int si = 0; si < 3; si++) {
        int stride = strides[si];
        int len = 64 / stride;
        float s = 0;
        for (int i = 0; i < len; i++) s += xf[i*stride];
        float m = s / len;
        float v = 0;
        for (int i = 0; i < len; i++) { float d = xf[i*stride] - m; v += d*d; }
        feat[29 + 2*si] = m;
        feat[29 + 2*si + 1] = sqrtf(v / len);
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    uint32_t *hd = (uint32_t *)wb;
    if (nw < 16 || hd[0] != 0x5453464D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    uint32_t n_feat = hd[1], n_hid = hd[2], n_cls = hd[3];
    if (n_feat != 35 || n_hid != 32 || n_cls != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t expected = 16 + 4*(35 + 35 + 35*32 + 32 + 32*2 + 2);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *feat_mean = (const float *)(hd + 4);
    const float *feat_std = feat_mean + 35;
    const float *W1 = feat_std + 35;
    const float *b1 = W1 + 35*32;
    const float *W2 = b1 + 32;
    const float *b2 = W2 + 32*2;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[35], hidden[32], logits[2];
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        // normalize
        for (int j = 0; j < 35; j++) feat[j] = (feat[j] - feat_mean[j]) / feat_std[j];
        // hidden layer: 35 -> 32 ReLU
        for (int h = 0; h < 32; h++) {
            float acc = b1[h];
            for (int j = 0; j < 35; j++) acc += feat[j] * W1[j*32 + h];
            hidden[h] = acc > 0 ? acc : 0;
        }
        // output: 32 -> 2
        for (int c = 0; c < 2; c++) {
            float acc = b2[c];
            for (int h = 0; h < 32; h++) acc += hidden[h] * W2[h*2 + c];
            logits[c] = acc;
        }
        // argmax (first max wins)
        out_byte = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```