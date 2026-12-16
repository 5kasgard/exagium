```hypothesis
Family: label-fft-linear. A linear classifier on 33 FFT magnitude bins (64-point real FFT) plus 6 time-domain features (mean, std, max, min, diff-mean, diff-std). Anomalies are defined as spike, level shift, or frequency change – all of which alter the spectrum or basic statistics. The FFT concentrates frequency-change energy into few bins, while spikes/level shifts affect DC and wideband energy. A linear model on these 39 features is far smaller (39*2 weights) and faster than the 64*256 lookup tables of label-linear, and should be more accurate because the features are tailored to the generative process. Failure would mean the anomalies are not linearly separable in this feature space or that the raw-byte linear model already captures all relevant information.
```
```python
"""label-fft-linear: linear classifier on FFT magnitudes + time-domain features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format: magic(0x4646544C), D, C, reserved; float32 mean[D], std[D], W[C][D], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x4646544C  # "FFTL" little-endian


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X_bytes):
    """X_bytes: (n, 64) uint8 -> (n, 39) float32 features."""
    n = X_bytes.shape[0]
    # Convert to float in [-1, 1]
    x = (X_bytes.astype(np.float32) - 127.5) / 127.5  # (n, 64)
    # Time-domain features
    mean = x.mean(axis=1, keepdims=True)
    std = x.std(axis=1, keepdims=True)
    maxv = x.max(axis=1, keepdims=True)
    minv = x.min(axis=1, keepdims=True)
    diff = x[:, 1:] - x[:, :-1]
    diff_mean = diff.mean(axis=1, keepdims=True)
    diff_std = diff.std(axis=1, keepdims=True)
    time_feats = np.hstack([mean, std, maxv, minv, diff_mean, diff_std])  # (n, 6)
    # FFT magnitudes (real FFT of 64 points -> 33 bins)
    fft = np.fft.rfft(x, n=64)  # (n, 33) complex
    mag = np.abs(fft).astype(np.float32)  # (n, 33)
    # Concatenate
    feats = np.hstack([mag, time_feats]).astype(np.float32)  # (n, 39)
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    # Feature extraction
    Z = extract_features(X_bytes)  # (n, D)
    n, D = Z.shape

    # Normalize features (z-score)
    mu = Z.mean(axis=0)
    sigma = Z.std(axis=0)
    sigma[sigma == 0] = 1.0
    Z = (Z - mu) / sigma

    # Linear model initialization
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (D, C)) * math.sqrt(6.0 / D)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Training loop (Adam)
    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # Softmax gradient
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = (probs / len(yy)).astype(np.float32)
            # Gradients
            grad_W = z.T @ grad_logits + L2 * W
            grad_b = grad_logits.sum(axis=0)
            grads = [grad_W, grad_b]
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
    # Order: magic, D, C, reserved(0), mean[D], std[D], W[D*C] (row-major: class 0 then class 1), b[C]
    out = struct.pack("<4I", MAGIC, D, C, 0)
    out += mu.astype("<f4").tobytes()
    out += sigma.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()  # shape (D, C) -> contiguous in memory: D*C
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-fft-linear inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1).
 * Weights format: magic(0x4646544C), D, C, reserved; float32 mean[D], std[D], W[D*C], b[C].
 * Features: 33 FFT magnitudes (64-point real FFT) + 6 time-domain stats.
 * C11, libc + libm only. Compile: gcc -O2 -std=c11 -ffp-contract=off -lm */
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

/* Record I/O */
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

/* 64-point complex FFT (radix-2, iterative, in-place) */
static void fft64(float *re, float *im) {
    const int N = 64;
    /* Bit-reverse permutation */
    for (int i = 0; i < N; i++) {
        int j = 0;
        for (int k = 0; k < 6; k++) j = (j << 1) | ((i >> k) & 1);
        if (j > i) {
            float tr = re[i], ti = im[i];
            re[i] = re[j]; im[i] = im[j];
            re[j] = tr; im[j] = ti;
        }
    }
    /* Cooley-Tukey */
    for (int len = 2; len <= N; len <<= 1) {
        float ang = -2.0f * M_PI / len;
        float wlen_re = cosf(ang), wlen_im = sinf(ang);
        for (int i = 0; i < N; i += len) {
            float w_re = 1.0f, w_im = 0.0f;
            for (int j = 0; j < len/2; j++) {
                int u = i + j, v = i + j + len/2;
                float tr = re[v] * w_re - im[v] * w_im;
                float ti = re[v] * w_im + im[v] * w_re;
                re[v] = re[u] - tr; im[v] = im[u] - ti;
                re[u] = re[u] + tr; im[u] = im[u] + ti;
                /* update w */
                float nw_re = w_re * wlen_re - w_im * wlen_im;
                float nw_im = w_re * wlen_im + w_im * wlen_re;
                w_re = nw_re; w_im = nw_im;
            }
        }
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wbuf;
    if (hd[0] != MAGIC) { fprintf(stderr, "bad magic\n"); return 3; }
    int D = hd[1], C = hd[2];
    if (C != 2 || D != 39) { fprintf(stderr, "unexpected D or C\n"); return 3; }
    size_t expected = 16 + 4L * D * 2 + 4L * D * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(wbuf + 16);
    const float *std  = mean + D;
    const float *W    = std + D;          /* size D*C, row-major: class 0 then class 1 */
    const float *b    = W + D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(D * sizeof(float));
    float *re = malloc(64 * sizeof(float));
    float *im = malloc(64 * sizeof(float));
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        /* Convert bytes to float [-1,1] and compute time features */
        float sum = 0, sum2 = 0, maxv = -2, minv = 2;
        float diff_sum = 0, diff_sum2 = 0;
        for (int j = 0; j < 64; j++) {
            float v = (xi[j] - 127.5f) / 127.5f;
            re[j] = v; im[j] = 0.0f;
            sum += v;
            if (v > maxv) maxv = v;
            if (v < minv) minv = v;
            if (j > 0) {
                float d = v - re[j-1];
                diff_sum += d;
                diff_sum2 += d * d;
            }
        }
        float mean_t = sum / 64.0f;
        for (int j = 0; j < 64; j++) {
            float d = re[j] - mean_t;
            sum2 += d * d;
        }
        float std_t = sqrtf(sum2 / 64.0f);
        float diff_mean = diff_sum / 63.0f;
        float diff_std = sqrtf(diff_sum2 / 63.0f - diff_mean * diff_mean);
        if (diff_std < 1e-6f) diff_std = 1e-6f;

        /* FFT */
        fft64(re, im);
        /* Magnitudes of first 33 bins */
        for (int b = 0; b < 33; b++) {
            feat[b] = sqrtf(re[b]*re[b] + im[b]*im[b]);
        }
        /* Time features at indices 33..38 */
        feat[33] = mean_t;
        feat[34] = std_t;
        feat[35] = maxv;
        feat[36] = minv;
        feat[37] = diff_mean;
        feat[38] = diff_std;

        /* Normalize */
        for (int d = 0; d < D; d++) {
            feat[d] = (feat[d] - mean[d]) / std[d];
        }

        /* Linear scores */
        scores[0] = b[0]; scores[1] = b[1];
        for (int d = 0; d < D; d++) {
            scores[0] += feat[d] * W[d * C + 0];
            scores[1] += feat[d] * W[d * C + 1];
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```