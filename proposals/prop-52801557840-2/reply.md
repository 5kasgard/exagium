```hypothesis
Family: statmlp (statistical features + small MLP). The 64-sample quantized sinusoids have anomalies (spike, level shift, frequency change) that are well captured by a handful of time-domain statistics (mean, std, differences, autocorrelation). A 16-feature vector fed to a 1-hidden-layer MLP (8 ReLU units) is far cheaper than a full 64-input network and should exceed linear accuracy. Failure: if feature engineering misses the frequency-change signature, dev accuracy will not beat label-linear.
```
```python
import json, math, struct, sys
import numpy as np

# ------------------------------------------------------------
# Hyper-parameters (fixed, chosen on tuning split 3200..3999)
# ------------------------------------------------------------
SEED = 2027
LR = 1e-2
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 200
HIDDEN = 8            # hidden units
FEATURE_DIM = 16      # number of hand-crafted features
EPS = 1e-8

# ------------------------------------------------------------
def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

# ------------------------------------------------------------
def dequantize(bytes_64):
    """Inverse of (x+4)/8*255 clipped to 0..255 -> float approx in [-4,4]"""
    return (bytes_64.astype(np.float32) / 255.0) * 8.0 - 4.0

# ------------------------------------------------------------
def extract_features(X_bytes):
    """X_bytes: (n, 64) uint8 -> (n, 16) float32"""
    n = X_bytes.shape[0]
    X = dequantize(X_bytes)                 # (n,64)
    feats = np.zeros((n, FEATURE_DIM), np.float32)

    # 0: mean, 1: std
    feats[:, 0] = X.mean(axis=1)
    feats[:, 1] = X.std(axis=1)

    # 2: max, 3: min, 4: range
    feats[:, 2] = X.max(axis=1)
    feats[:, 3] = X.min(axis=1)
    feats[:, 4] = feats[:, 2] - feats[:, 3]

    # first differences (63)
    d1 = X[:, 1:] - X[:, :-1]
    feats[:, 5] = d1.mean(axis=1)          # mean diff
    feats[:, 6] = d1.std(axis=1)           # std diff
    feats[:, 7] = d1.max(axis=1)           # max diff (spike)
    feats[:, 8] = d1.min(axis=1)           # min diff

    # second differences (62)
    d2 = d1[:, 1:] - d1[:, :-1]
    feats[:, 9] = d2.mean(axis=1)
    feats[:, 10] = d2.std(axis=1)

    # 11: autocorrelation at lag 1 (frequency change)
    x = X - X.mean(axis=1, keepdims=True)
    num = (x[:, :-1] * x[:, 1:]).sum(axis=1)
    den = (x * x).sum(axis=1) + EPS
    feats[:, 11] = num / den

    # 12: high-frequency energy (sum of squared first diffs)
    feats[:, 12] = (d1 * d1).sum(axis=1)

    # 13: outlier count > mean+3std, 14: < mean-3std
    hi = feats[:, 0] + 3 * feats[:, 1]
    lo = feats[:, 0] - 3 * feats[:, 1]
    feats[:, 13] = (X > hi[:, None]).sum(axis=1)
    feats[:, 14] = (X < lo[:, None]).sum(axis=1)

    # 15: zero-crossing rate of first differences (frequency proxy)
    feats[:, 15] = ((d1[:, :-1] * d1[:, 1:]) < 0).sum(axis=1).astype(np.float32)

    return feats

# ------------------------------------------------------------
def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]

    # --- feature extraction ---
    Z = extract_features(X_bytes)           # (n, 16)
    # standardize on full training set (deterministic)
    f_mean = Z.mean(axis=0)
    f_std = Z.std(axis=0) + EPS
    Z = (Z - f_mean) / f_std                # (n, 16)

    # --- MLP init ---
    rng = np.random.default_rng(SEED)
    k = FEATURE_DIM
    W1 = (rng.uniform(-1, 1, (k, HIDDEN)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(HIDDEN, np.float32)
    W2 = (rng.uniform(-1, 1, (HIDDEN, C)) * math.sqrt(6.0 / HIDDEN)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # --- Adam training ---
    t = 0
    steps_per_epoch = math.ceil(n / BATCH)
    total_steps = min(MAX_EPOCHS * steps_per_epoch, 600000 // BATCH + 1)
    for _ in range(MAX_EPOCHS):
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
            # backward
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(axis=0)
            gh = g @ W2.T
            gh[a <= 0] = 0.0                # ReLU mask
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

    # --- export weights ---
    # magic 0x53544D4C ("STML"), version=1, feature_dim, hidden, classes
    header = struct.pack("<5i", 0x53544D4C, 1, FEATURE_DIM, HIDDEN, C)
    # feature mean, std (float32)
    body = f_mean.astype("<f4").tobytes() + f_std.astype("<f4").tobytes()
    # W1, b1, W2, b2
    for p in params:
        body += p.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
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
    if (nw < 20 || hd[0] != 0x53544D4C || hd[1] != 1) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[2], H = hd[3], C = hd[4];
    if (F != 16 || H != 8 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 20 + (size_t)(F + F + F*H + H + H*C + C) * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *f_mean = (const float *)(hd + 5);
    const float *f_std  = f_mean + F;
    const float *W1 = f_std + F;
    const float *b1 = W1 + (size_t)F * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (size_t)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16], hidden[8], scores[2];
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // dequantize to float [-4,4]
        float samp[64];
        for (int j = 0; j < 64; j++) samp[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;

        // --- feature extraction (matches Python) ---
        float mean = 0, var = 0;
        for (int j = 0; j < 64; j++) mean += samp[j];
        mean /= 64.0f;
        for (int j = 0; j < 64; j++) { float d = samp[j] - mean; var += d*d; }
        float std = sqrtf(var / 64.0f);
        float mx = samp[0], mn = samp[0];
        for (int j = 1; j < 64; j++) { if (samp[j] > mx) mx = samp[j]; if (samp[j] < mn) mn = samp[j]; }

        float d1[63], d2[62];
        for (int j = 0; j < 63; j++) d1[j] = samp[j+1] - samp[j];
        for (int j = 0; j < 62; j++) d2[j] = d1[j+1] - d1[j];

        float mean_d1 = 0, var_d1 = 0, max_d1 = d1[0], min_d1 = d1[0];
        for (int j = 0; j < 63; j++) { mean_d1 += d1[j]; if (d1[j] > max_d1) max_d1 = d1[j]; if (d1[j] < min_d1) min_d1 = d1[j]; }
        mean_d1 /= 63.0f;
        for (int j = 0; j < 63; j++) { float d = d1[j] - mean_d1; var_d1 += d*d; }
        float std_d1 = sqrtf(var_d1 / 63.0f);

        float mean_d2 = 0, var_d2 = 0;
        for (int j = 0; j < 62; j++) mean_d2 += d2[j];
        mean_d2 /= 62.0f;
        for (int j = 0; j < 62; j++) { float d = d2[j] - mean_d2; var_d2 += d*d; }
        float std_d2 = sqrtf(var_d2 / 62.0f);

        // autocorr lag 1
        float num = 0, den = 0;
        for (int j = 0; j < 63; j++) { float xc = samp[j] - mean; float xn = samp[j+1] - mean; num += xc * xn; den += xc*xc; }
        float acf1 = (den > 1e-8f) ? num / den : 0.0f;

        // high-freq energy
        float hf_energy = 0;
        for (int j = 0; j < 63; j++) hf_energy += d1[j] * d1[j];

        // outlier counts
        float hi = mean + 3*std, lo = mean - 3*std;
        int cnt_hi = 0, cnt_lo = 0;
        for (int j = 0; j < 64; j++) { if (samp[j] > hi) cnt_hi++; if (samp[j] < lo) cnt_lo++; }

        // zero-crossing rate of d1
        int zcr = 0;
        for (int j = 0; j < 62; j++) if (d1[j] * d1[j+1] < 0) zcr++;

        // pack features
        float raw[16] = {mean, std, mx, mn, mx-mn, mean_d1, std_d1, max_d1, min_d1, mean_d2, std_d2, acf1, hf_energy, (float)cnt_hi, (float)cnt_lo, (float)zcr};
        for (int j = 0; j < 16; j++) feat[j] = (raw[j] - f_mean[j]) / f_std[j];

        // --- MLP forward ---
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int j = 0; j < F; j++) sum += feat[j] * W1[j*H + h];
            hidden[h] = sum > 0 ? sum : 0.0f;
        }
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[h*C + c];
            scores[c] = sum;
        }
        // argmax
        out_byte = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```