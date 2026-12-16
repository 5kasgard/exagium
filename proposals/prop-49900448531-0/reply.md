```hypothesis
Family: label-spectral. Anomalies in noisy sinusoids (spikes, level shifts, frequency changes) are best captured by spectral magnitudes at a few key frequencies plus basic statistics (mean, std, max diffs). A linear classifier on these ~12 features should beat per-position linear models with far fewer parameters and lower inference cost. Failure would show if the normal sinusoid frequency varies widely across windows, making fixed frequencies ineffective.
```
```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
# Candidate frequency sets to try on tuning split (last 20% of train)
CANDIDATE_FREQ_SETS = [
    [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4],
    [0.08, 0.12, 0.16, 0.2, 0.24, 0.28, 0.32, 0.36],
    [0.06, 0.11, 0.16, 0.21, 0.26, 0.31, 0.36, 0.41],
    [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45],
]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def dequantize(bytes_arr):
    # (x+4)/8*255 -> x = byte/255*8 - 4
    return (bytes_arr.astype(np.float32) / 255.0) * 8.0 - 4.0

def goertzel_magnitudes(signal, freqs):
    # signal: (64,) float32, freqs: list of cycles per sample
    n = len(signal)
    mags = np.zeros(len(freqs), dtype=np.float32)
    for idx, f in enumerate(freqs):
        w = 2.0 * math.pi * f
        coeff = 2.0 * math.cos(w)
        s0, s1, s2 = 0.0, 0.0, 0.0
        for x in signal:
            s0 = x + coeff * s1 - s2
            s2 = s1
            s1 = s0
        real = s1 - s2 * math.cos(w)
        imag = s2 * math.sin(w)
        mags[idx] = math.sqrt(real*real + imag*imag)
    return mags

def extract_features(X_bytes, freqs):
    # X_bytes: (n, 64) uint8
    n = X_bytes.shape[0]
    F = 4 + len(freqs)
    feats = np.zeros((n, F), dtype=np.float32)
    for i in range(n):
        sig = dequantize(X_bytes[i])
        feats[i, 0] = sig.mean()
        feats[i, 1] = sig.std()
        diff1 = np.abs(np.diff(sig))
        feats[i, 2] = diff1.max() if len(diff1) else 0.0
        diff2 = np.abs(np.diff(sig, n=2))
        feats[i, 3] = diff2.max() if len(diff2) else 0.0
        mags = goertzel_magnitudes(sig, freqs)
        feats[i, 4:] = mags
    return feats

def train_logreg(Z, y, C, rng):
    n, k = Z.shape
    W = np.zeros((k, C), np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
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
    return W, b

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]
    # Split: last 20% for tuning
    split = int(n * 0.8)
    X_train, X_tune = X_bytes[:split], X_bytes[split:]
    y_train, y_tune = y[:split], y[split:]

    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_freqs = None
    best_W = None
    best_b = None
    best_mean = None
    best_inv_std = None

    for freqs in CANDIDATE_FREQ_SETS:
        feats_train = extract_features(X_train, freqs)
        feats_tune = extract_features(X_tune, freqs)
        # Normalize on train
        mean = feats_train.mean(axis=0)
        std = feats_train.std(axis=0)
        std[std == 0] = 1.0
        inv_std = 1.0 / std
        Z_train = (feats_train - mean) * inv_std
        Z_tune = (feats_tune - mean) * inv_std
        W, b = train_logreg(Z_train, y_train, C, np.random.default_rng(SEED))
        # Evaluate on tune
        logits = Z_tune @ W + b
        preds = logits.argmax(axis=1)
        acc = (preds == y_tune).mean()
        if acc > best_acc:
            best_acc = acc
            best_freqs = freqs
            best_W, best_b = W.copy(), b.copy()
            best_mean, best_inv_std = mean.copy(), inv_std.copy()

    # Retrain on all data with best frequencies
    feats_all = extract_features(X_bytes, best_freqs)
    mean = feats_all.mean(axis=0)
    std = feats_all.std(axis=0)
    std[std == 0] = 1.0
    inv_std = 1.0 / std
    Z_all = (feats_all - mean) * inv_std
    W, b = train_logreg(Z_all, y, C, np.random.default_rng(SEED))

    # Write weights.bin
    K = len(best_freqs)
    F = 4 + K
    magic = 0x53504354  # 'SPCT'
    out = struct.pack("<4i", magic, K, F, C)
    out += np.array(best_freqs, dtype=np.float32).tobytes()
    out += best_mean.astype(np.float32).tobytes()
    out += best_inv_std.astype(np.float32).tobytes()
    out += W.astype(np.float32).tobytes()  # shape (F, C)
    out += b.astype(np.float32).tobytes()
    open(sys.argv[4], "wb").write(out)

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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x53504354) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int K = hd[1], F = hd[2], C = hd[3];
    if (C != 2 || F != 4 + K) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 16 + 4*K + 4*F + 4*F + 4*C*F + 4*C;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *freqs = (const float *)(hd + 4);
    const float *mean = freqs + K;
    const float *inv_std = mean + F;
    const float *W = inv_std + F;  // shape (F, C) row-major
    const float *b = W + (size_t)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *signal = malloc(64 * sizeof(float));
    float *feats = malloc(F * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        // Dequantize
        for (int j = 0; j < 64; j++) {
            signal[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;
        }
        // Features: mean, std, max|diff1|, max|diff2|, then K Goertzel magnitudes
        float sum = 0.0f, sum2 = 0.0f;
        for (int j = 0; j < 64; j++) {
            sum += signal[j];
            sum2 += signal[j] * signal[j];
        }
        float m = sum / 64.0f;
        float std = sqrtf(sum2 / 64.0f - m * m);
        feats[0] = m;
        feats[1] = std;
        float max_diff1 = 0.0f, max_diff2 = 0.0f;
        for (int j = 0; j < 63; j++) {
            float d = fabsf(signal[j+1] - signal[j]);
            if (d > max_diff1) max_diff1 = d;
        }
        for (int j = 0; j < 62; j++) {
            float d = fabsf(signal[j+2] - signal[j]);
            if (d > max_diff2) max_diff2 = d;
        }
        feats[2] = max_diff1;
        feats[3] = max_diff2;
        // Goertzel for each frequency
        for (int fi = 0; fi < K; fi++) {
            float f = freqs[fi];
            float w = 2.0f * 3.14159265358979323846f * f;
            float coeff = 2.0f * cosf(w);
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
            for (int j = 0; j < 64; j++) {
                s0 = signal[j] + coeff * s1 - s2;
                s2 = s1;
                s1 = s0;
            }
            float real = s1 - s2 * cosf(w);
            float imag = s2 * sinf(w);
            feats[4 + fi] = sqrtf(real*real + imag*imag);
        }
        // Normalize
        for (int j = 0; j < F; j++) {
            feats[j] = (feats[j] - mean[j]) * inv_std[j];
        }
        // Classify
        for (int c = 0; c < C; c++) {
            float acc = b[c];
            for (int j = 0; j < F; j++) {
                acc += feats[j] * W[j * C + c];
            }
            scores[c] = acc;
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```