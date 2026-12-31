```hypothesis
Family: diffmlp (difference-based MLP). Anomalies in noisy sinusoids manifest as outliers in temporal derivatives: spikes produce large 1st differences, level shifts produce sustained 1st-difference offsets, frequency changes alter 2nd-difference statistics. A small MLP on 24 handcrafted temporal/spectral features (differences, rolling moments, DFT magnitudes) should exceed linear accuracy at ~5k insn/item. Failure: dev accuracy ≤ 0.970 (linear level).
```
```python
"""diffmlp: temporal-difference features + tiny MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only."""
import json, math, struct, sys
import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
HIDDEN = 16  # hidden units

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

# ---- feature extraction (match infer.c exactly) ----
def extract_features(X_bytes: np.ndarray) -> np.ndarray:
    """X_bytes: (n, 64) uint8. Returns (n, 24) float32 features."""
    n = X_bytes.shape[0]
    # Convert to approximate original signal range [-4, 4]
    x = X_bytes.astype(np.float32) * (8.0 / 255.0) - 4.0  # (n, 64)
    feats = np.zeros((n, 24), dtype=np.float32)

    # 0: mean, 1: std
    feats[:, 0] = x.mean(axis=1)
    feats[:, 1] = x.std(axis=1)

    # 1st differences
    d1 = x[:, 1:] - x[:, :-1]           # (n, 63)
    ad1 = np.abs(d1)
    feats[:, 2] = ad1.max(axis=1)       # max |d1| (spike)
    feats[:, 3] = ad1.mean(axis=1)      # mean |d1|

    # 2nd differences
    d2 = d1[:, 1:] - d1[:, :-1]         # (n, 62)
    ad2 = np.abs(d2)
    feats[:, 4] = ad2.max(axis=1)       # max |d2| (level shift edge)
    feats[:, 5] = ad2.mean(axis=1)      # mean |d2|

    # Rolling stats over 4 quarters (16 samples each)
    for q in range(4):
        seg = x[:, q*16:(q+1)*16]
        feats[:, 6+q] = seg.mean(axis=1)
        feats[:, 10+q] = seg.std(axis=1)

    # DFT magnitudes at 4 frequencies (k=1,2,4,8 cycles per 64 samples)
    # Real DFT: X[k] = sum_n x[n] * exp(-2j*pi*k*n/64)
    # We only need magnitude. Compute via dot products with cos/sin.
    n_samples = 64
    for idx, k in enumerate((1, 2, 4, 8)):
        theta = 2.0 * math.pi * k * np.arange(n_samples) / n_samples
        cosv = np.cos(theta).astype(np.float32)
        sinv = np.sin(theta).astype(np.float32)
        re = x @ cosv
        im = x @ sinv
        feats[:, 14+idx] = np.sqrt(re*re + im*im)  # magnitude

    # 18: high-frequency energy (sum of squared magnitudes for k=16,32)
    # Approximate by total variance minus low-freq power
    # Simpler: energy in d1 (high-pass)
    feats[:, 18] = (d1 * d1).mean(axis=1)

    # 19: zero-crossing rate of d1 (sign changes)
    zc = ((d1[:, 1:] * d1[:, :-1]) < 0).sum(axis=1)
    feats[:, 19] = zc.astype(np.float32) / 62.0

    # 20: skew of x
    xc = x - x.mean(axis=1, keepdims=True)
    std = x.std(axis=1, keepdims=True) + 1e-6
    feats[:, 20] = ((xc / std) ** 3).mean(axis=1)

    # 21: kurtosis excess
    feats[:, 21] = ((xc / std) ** 4).mean(axis=1) - 3.0

    # 22: max value, 23: min value
    feats[:, 22] = x.max(axis=1)
    feats[:, 23] = x.min(axis=1)

    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]  # 2
    assert X_bytes.shape[1] == 64

    rng = np.random.default_rng(SEED)
    X_feat = extract_features(X_bytes)  # (n, 24)
    n, d = X_feat.shape
    assert d == 24

    # Standardize features on training set
    f_mean = X_feat.mean(axis=0).astype(np.float32)
    f_std = X_feat.std(axis=0).astype(np.float32)
    f_std[f_std < 1e-6] = 1.0
    Z = ((X_feat - f_mean) / f_std).astype(np.float32)  # (n, 24)

    # MLP: 24 -> HIDDEN (ReLU) -> 2 (linear)
    W1 = (rng.uniform(-1, 1, (d, HIDDEN)) * math.sqrt(6.0 / d)).astype(np.float32)
    b1 = np.zeros(HIDDEN, np.float32)
    W2 = (rng.uniform(-1, 1, (HIDDEN, C)) * math.sqrt(6.0 / HIDDEN)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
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
            a1 = z @ W1 + b1
            h = np.maximum(a1, 0)
            logits = h @ W2 + b2
            g = softmax_grad(logits, yy)
            # backward
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(axis=0)
            gh = g @ W2.T
            gh[a1 <= 0] = 0.0  # ReLU mask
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

    # Export weights: magic, d, H, C, f_mean[24], f_std[24], W1[24*H], b1[H], W2[H*2], b2[2]
    magic = 0x444D4C50  # 'DMLP'
    out = struct.pack("<5i", magic, d, HIDDEN, C, 24)  # 24 features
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
/* diffmlp infer: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0/1). */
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
    if (nw < 20 || hd[0] != 0x444D4C50) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], nfeat = hd[4];
    if (d != 64 || nfeat != 24 || C != 2 || H != 16) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * (24 + 24 + 24*16 + 16 + 16*2 + 2);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *f_mean = (const float *)(hd + 5);
    const float *f_std  = f_mean + 24;
    const float *W1 = f_std + 24;
    const float *b1 = W1 + 24*16;
    const float *W2 = b1 + 16;
    const float *b2 = W2 + 16*2;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[24], z[24], h[16], logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Convert bytes to float signal [-4,4]
        float xs[64];
        for (int j = 0; j < 64; j++) xs[j] = xi[j] * (8.0f / 255.0f) - 4.0f;

        // ---- feature extraction (MUST match train.py exactly) ----
        // 0: mean, 1: std
        float sum = 0.0f, sum2 = 0.0f;
        for (int j = 0; j < 64; j++) { sum += xs[j]; sum2 += xs[j]*xs[j]; }
        float mean = sum / 64.0f;
        float std = sqrtf(fmaxf(0.0f, sum2/64.0f - mean*mean));
        feat[0] = mean; feat[1] = std;

        // 1st differences
        float d1[63], ad1_sum = 0.0f, ad1_max = 0.0f;
        for (int j = 0; j < 63; j++) {
            float d = xs[j+1] - xs[j];
            d1[j] = d;
            float ad = fabsf(d);
            ad1_sum += ad;
            if (ad > ad1_max) ad1_max = ad;
        }
        feat[2] = ad1_max;
        feat[3] = ad1_sum / 63.0f;

        // 2nd differences
        float d2[62], ad2_sum = 0.0f, ad2_max = 0.0f;
        for (int j = 0; j < 62; j++) {
            float d = d1[j+1] - d1[j];
            d2[j] = d;
            float ad = fabsf(d);
            ad2_sum += ad;
            if (ad > ad2_max) ad2_max = ad;
        }
        feat[4] = ad2_max;
        feat[5] = ad2_sum / 62.0f;

        // Rolling stats over 4 quarters
        for (int q = 0; q < 4; q++) {
            float sq = 0.0f, sq2 = 0.0f;
            for (int j = 0; j < 16; j++) {
                float v = xs[q*16 + j];
                sq += v; sq2 += v*v;
            }
            float m = sq / 16.0f;
            feat[6+q] = m;
            feat[10+q] = sqrtf(fmaxf(0.0f, sq2/16.0f - m*m));
        }

        // DFT magnitudes at k=1,2,4,8
        for (int idx = 0; idx < 4; idx++) {
            int k_freq = (idx==0)?1:(idx==1)?2:(idx==2)?4:8;
            float re = 0.0f, im = 0.0f;
            for (int j = 0; j < 64; j++) {
                float theta = 2.0f * 3.14159265358979323846f * k_freq * j / 64.0f;
                re += xs[j] * cosf(theta);
                im += xs[j] * sinf(theta);
            }
            feat[14+idx] = sqrtf(re*re + im*im);
        }

        // 18: high-freq energy (mean d1^2)
        float d1_sq_sum = 0.0f;
        for (int j = 0; j < 63; j++) d1_sq_sum += d1[j]*d1[j];
        feat[18] = d1_sq_sum / 63.0f;

        // 19: zero-crossing rate of d1
        int zc = 0;
        for (int j = 0; j < 62; j++) if (d1[j] * d1[j+1] < 0.0f) zc++;
        feat[19] = zc / 62.0f;

        // 20: skew, 21: kurtosis excess
        float m3 = 0.0f, m4 = 0.0f;
        if (std < 1e-6f) std = 1e-6f;
        for (int j = 0; j < 64; j++) {
            float z = (xs[j] - mean) / std;
            m3 += z*z*z;
            m4 += z*z*z*z;
        }
        feat[20] = m3 / 64.0f;
        feat[21] = m4 / 64.0f - 3.0f;

        // 22: max, 23: min
        float mx = xs[0], mn = xs[0];
        for (int j = 1; j < 64; j++) {
            if (xs[j] > mx) mx = xs[j];
            if (xs[j] < mn) mn = xs[j];
        }
        feat[22] = mx; feat[23] = mn;

        // Standardize
        for (int j = 0; j < 24; j++) z[j] = (feat[j] - f_mean[j]) / f_std[j];

        // MLP forward: 24 -> 16 (ReLU) -> 2
        for (int u = 0; u < 16; u++) {
            float acc = b1[u];
            for (int j = 0; j < 24; j++) acc += z[j] * W1[j*16 + u];
            h[u] = acc > 0.0f ? acc : 0.0f;
        }
        for (int c = 0; c < 2; c++) {
            float acc = b2[c];
            for (int u = 0; u < 16; u++) acc += h[u] * W2[u*2 + c];
            logits[c] = acc;
        }

        // Argmax (first max wins)
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```