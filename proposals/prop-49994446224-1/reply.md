```hypothesis
Family: label-handcrafted. Compute 12 handcrafted time-series features (mean, std, range, zero-crossings, autocorr lag1, diff energy, max 1st/2nd diff, level-shift score, spectral flatness, entropy) from the 64-sample window, z-score them using training statistics, then a logistic regression. Anomalies (spike, level shift, frequency change) manifest strongly in these features, so a small linear model on them should beat per-byte linear while being faster (12 features vs 64*256 table lookups). Failure: dev accuracy <= label-linear.
```

```python
"""label-handcrafted: handcrafted features + logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
F = 12  # number of handcrafted features


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def byte_to_float(b):
    # inverse of (x+4)/8*255 rounded/clipped to 0..255
    return (b.astype(np.float32) / 255.0) * 8.0 - 4.0


def compute_features(X_bytes):
    # X_bytes: (n, 64) uint8
    n = X_bytes.shape[0]
    X = byte_to_float(X_bytes)  # (n, 64) float32
    feats = np.zeros((n, F), dtype=np.float32)
    for i in range(n):
        x = X[i]
        mu = x.mean()
        sd = x.std()
        feats[i, 0] = mu
        feats[i, 1] = sd
        feats[i, 2] = x.max() - x.min()
        # zero crossings of demeaned signal
        xd = x - mu
        zc = ((xd[:-1] * xd[1:]) < 0).sum()
        feats[i, 3] = zc
        # autocorr lag 1
        if sd > 1e-6:
            feats[i, 4] = (xd[:-1] * xd[1:]).sum() / (xd * xd).sum()
        else:
            feats[i, 4] = 0.0
        # diff energy
        diff = x[1:] - x[:-1]
        feats[i, 5] = (diff * diff).sum()
        feats[i, 6] = np.abs(diff).max()
        # second diff max abs
        diff2 = x[2:] - 2 * x[1:-1] + x[:-2]
        feats[i, 7] = np.abs(diff2).max() if len(diff2) else 0.0
        # level shift score: max |x[i] - median(window)|
        win = 5
        ls = 0.0
        for j in range(64):
            lo = max(0, j - win)
            hi = min(64, j + win + 1)
            med = np.median(x[lo:hi])
            ls = max(ls, abs(x[j] - med))
        feats[i, 8] = ls
        # spectral flatness (geometric/arithmetic mean of periodogram)
        # simple DFT at 4 frequencies
        freqs = np.array([0.125, 0.25, 0.375, 0.5])  # cycles per sample
        t = np.arange(64, dtype=np.float32)
        spec = np.zeros(4, dtype=np.float32)
        for k, f in enumerate(freqs):
            c = np.cos(2 * np.pi * f * t)
            s = np.sin(2 * np.pi * f * t)
            spec[k] = (x @ c) ** 2 + (x @ s) ** 2
        spec = spec + 1e-6
        feats[i, 9] = np.exp(np.log(spec).mean()) / spec.mean()
        # entropy of histogram (8 bins)
        hist, _ = np.histogram(x, bins=8, range=(-4, 4), density=True)
        hist = hist[hist > 0]
        feats[i, 10] = -(hist * np.log(hist)).sum()
        # mean absolute deviation
        feats[i, 11] = np.abs(x - mu).mean()
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    # compute features
    Z = compute_features(X_bytes)
    n, k = Z.shape
    assert k == F
    # z-score features using training stats
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (Z - mu) / sd
    # logistic regression (Adam)
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            probs = np.exp(logits)
            probs /= probs.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    # pack weights: magic, F, C, mu[F], sd[F], W[F*C], b[C] (all float32 little-endian)
    magic = 0x48434631  # 'HCF1'
    out = struct.pack("<3i", magic, F, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-handcrafted infer: ./infer weights.bin in.rec N
 * Computes 12 handcrafted features, normalizes, linear score, argmax. */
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

static float median_of_window(const float *x, int idx, int win) {
    float vals[11]; int cnt = 0;
    int lo = idx - win; if (lo < 0) lo = 0;
    int hi = idx + win; if (hi >= 64) hi = 63;
    for (int i = lo; i <= hi; i++) vals[cnt++] = x[i];
    // simple sort for tiny array
    for (int i = 1; i < cnt; i++) {
        float key = vals[i]; int j = i - 1;
        while (j >= 0 && vals[j] > key) { vals[j+1] = vals[j]; j--; }
        vals[j+1] = key;
    }
    return vals[cnt/2];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 12 || hd[0] != 0x48434631) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F != 12 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 12 + 4L * (F + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }
    const float *mu = (const float *)(hd + 3);
    const float *sd = mu + F;
    const float *W = sd + F;
    const float *b = W + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[12], score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        // convert to float signal
        float sig[64];
        for (int j = 0; j < 64; j++) sig[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;

        // feature 0: mean
        float sum = 0.0f;
        for (int j = 0; j < 64; j++) sum += sig[j];
        float mean = sum / 64.0f;
        feat[0] = mean;

        // feature 1: std, feature 2: range, feature 3: zero crossings, feature 4: autocorr lag1,
        // feature 5: diff energy, feature 6: max abs diff, feature 7: max abs 2nd diff,
        // feature 8: level shift, feature 9: spectral flatness, feature 10: entropy, feature 11: mean abs dev
        float var = 0.0f, minv = sig[0], maxv = sig[0];
        for (int j = 0; j < 64; j++) {
            float d = sig[j] - mean;
            var += d * d;
            if (sig[j] < minv) minv = sig[j];
            if (sig[j] > maxv) maxv = sig[j];
        }
        float sdv = sqrtf(var / 64.0f);
        feat[1] = sdv;
        feat[2] = maxv - minv;

        // zero crossings of demeaned
        int zc = 0;
        for (int j = 0; j < 63; j++) {
            float d1 = sig[j] - mean;
            float d2 = sig[j+1] - mean;
            if (d1 * d2 < 0.0f) zc++;
        }
        feat[3] = (float)zc;

        // autocorr lag1
        float ac_num = 0.0f, ac_den = 0.0f;
        for (int j = 0; j < 63; j++) {
            float d1 = sig[j] - mean;
            float d2 = sig[j+1] - mean;
            ac_num += d1 * d2;
            ac_den += d1 * d1;
        }
        feat[4] = (ac_den > 1e-6f) ? ac_num / ac_den : 0.0f;

        // diff energy, max abs diff
        float diff_energy = 0.0f, max_abs_diff = 0.0f;
        for (int j = 0; j < 63; j++) {
            float d = sig[j+1] - sig[j];
            diff_energy += d * d;
            float ad = fabsf(d);
            if (ad > max_abs_diff) max_abs_diff = ad;
        }
        feat[5] = diff_energy;
        feat[6] = max_abs_diff;

        // max abs 2nd diff
        float max_abs_diff2 = 0.0f;
        for (int j = 0; j < 62; j++) {
            float d2 = sig[j+2] - 2.0f * sig[j+1] + sig[j];
            float ad2 = fabsf(d2);
            if (ad2 > max_abs_diff2) max_abs_diff2 = ad2;
        }
        feat[7] = max_abs_diff2;

        // level shift score
        float ls = 0.0f;
        for (int j = 0; j < 64; j++) {
            float med = median_of_window(sig, j, 5);
            float ad = fabsf(sig[j] - med);
            if (ad > ls) ls = ad;
        }
        feat[8] = ls;

        // spectral flatness at 4 frequencies
        float spec[4] = {0};
        const float freqs[4] = {0.125f, 0.25f, 0.375f, 0.5f};
        for (int k = 0; k < 4; k++) {
            float f = freqs[k];
            float cs = 0.0f, ss = 0.0f;
            for (int j = 0; j < 64; j++) {
                float angle = 2.0f * 3.14159265358979323846f * f * j;
                cs += sig[j] * cosf(angle);
                ss += sig[j] * sinf(angle);
            }
            spec[k] = cs * cs + ss * ss + 1e-6f;
        }
        float log_sum = 0.0f, arith_sum = 0.0f;
        for (int k = 0; k < 4; k++) {
            log_sum += logf(spec[k]);
            arith_sum += spec[k];
        }
        feat[9] = expf(log_sum / 4.0f) / (arith_sum / 4.0f);

        // entropy of 8-bin histogram
        int hist[8] = {0};
        for (int j = 0; j < 64; j++) {
            int bin = (int)((sig[j] + 4.0f) * 8.0f / 8.0f); // (x+4)/8 * 8
            if (bin < 0) bin = 0; else if (bin > 7) bin = 7;
            hist[bin]++;
        }
        float ent = 0.0f;
        for (int b = 0; b < 8; b++) if (hist[b] > 0) {
            float p = hist[b] / 64.0f;
            ent -= p * logf(p);
        }
        feat[10] = ent;

        // mean absolute deviation
        float mad = 0.0f;
        for (int j = 0; j < 64; j++) mad += fabsf(sig[j] - mean);
        feat[11] = mad / 64.0f;

        // normalize
        for (int f = 0; f < F; f++) feat[f] = (feat[f] - mu[f]) / sd[f];

        // linear score
        for (int c = 0; c < C; c++) {
            float s = b[c];
            for (int f = 0; f < F; f++) s += feat[f] * W[(long)f * C + c];
            score[c] = s;
        }

        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```