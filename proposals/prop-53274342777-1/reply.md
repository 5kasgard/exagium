```hypothesis
Family: label-temporal (handcrafted temporal features + linear classifier).
Why: Anomalies are spike, level shift, or frequency change in 64-sample sinusoids – all temporal patterns.
Label-linear uses independent per-byte statistics; adding differences, half-window stats, and DFT magnitudes
explicitly captures these patterns. A linear model on 228 features should beat label-linear on dev accuracy
with similar CPU cost (no hidden layer).
Failure: Dev accuracy ≤ label-linear, or inference >2× label-linear instructions/item.
```

```python
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

MAGIC = 0x54454D31  # 'TEM1'
N_FFT = 64
N_DFT = 33
HALF = 32
N_FEAT = 228


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):
    n = X.shape[0]
    Xf = X.astype(np.float32)
    feats = []
    feats.append(Xf)
    diff1 = Xf[:, 1:] - Xf[:, :-1]
    feats.append(diff1)
    diff2 = diff1[:, 1:] - diff1[:, :-1]
    feats.append(diff2)
    first_half = Xf[:, :HALF]
    second_half = Xf[:, HALF:]
    feats.append(first_half.mean(axis=1, keepdims=True))
    feats.append(first_half.std(axis=1, keepdims=True))
    feats.append(second_half.mean(axis=1, keepdims=True))
    feats.append(second_half.std(axis=1, keepdims=True))
    feats.append(np.abs(diff1).max(axis=1, keepdims=True))
    feats.append(np.abs(diff2).max(axis=1, keepdims=True))
    k_vals = np.arange(N_DFT, dtype=np.float32)
    n_vals = np.arange(N_FFT, dtype=np.float32)
    angles = 2 * np.pi * np.outer(k_vals, n_vals) / N_FFT
    cos_mat = np.cos(angles).astype(np.float32)
    sin_mat = -np.sin(angles).astype(np.float32)
    Re = Xf @ cos_mat.T
    Im = Xf @ sin_mat.T
    Mag = np.sqrt(Re * Re + Im * Im)
    feats.append(Mag)
    F = np.concatenate(feats, axis=1)
    return F, cos_mat, sin_mat


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2 and X.shape[1] == 64

    rng = np.random.default_rng(SEED)
    F, cos_mat, sin_mat = extract_features(X)
    n, d = F.shape
    assert d == N_FEAT

    mean = F.mean(axis=0).astype(np.float32)
    std = F.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Z = ((F - mean) / std).astype(np.float32)

    W = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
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
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9
                m += 0.1 * gr
                v *= 0.999
                v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    out = struct.pack("<3i", MAGIC, d, C)
    out += mean.tobytes()
    out += std.tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    out += cos_mat.astype("<f4").tobytes()
    out += sin_mat.astype("<f4").tobytes()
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

#define N_FFT 64
#define N_DFT 33
#define HALF 32
#define N_FEAT 228
#define N_CLASSES 2

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x54454D31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (d != N_FEAT || C != N_CLASSES) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 12L + (long)d * 4 * 2 + (long)d * C * 4 + (long)C * 4 + (long)N_DFT * N_FFT * 4 * 2;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 3);
    const float *std = mean + d;
    const float *W = std + d;
    const float *b = W + (long)d * C;
    const float *cos_mat = b + C;
    const float *sin_mat = cos_mat + (long)N_DFT * N_FFT;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * N_FEAT);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != N_FFT) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, N_FFT); return 3; }

        float xf[N_FFT];
        for (int j = 0; j < N_FFT; j++) xf[j] = (float)xi[j];

        int fidx = 0;
        for (int j = 0; j < N_FFT; j++) feat[fidx++] = xf[j];
        float diff1[N_FFT - 1];
        for (int j = 0; j < N_FFT - 1; j++) {
            diff1[j] = xf[j+1] - xf[j];
            feat[fidx++] = diff1[j];
        }
        for (int j = 0; j < N_FFT - 2; j++) {
            feat[fidx++] = diff1[j+1] - diff1[j];
        }
        float sum1 = 0, sum2 = 0, sum1sq = 0, sum2sq = 0;
        for (int j = 0; j < HALF; j++) {
            sum1 += xf[j]; sum1sq += xf[j] * xf[j];
            sum2 += xf[HALF + j]; sum2sq += xf[HALF + j] * xf[HALF + j];
        }
        float mean1 = sum1 / HALF, mean2 = sum2 / HALF;
        float std1 = sqrtf(fmaxf(0.0f, sum1sq / HALF - mean1 * mean1));
        float std2 = sqrtf(fmaxf(0.0f, sum2sq / HALF - mean2 * mean2));
        feat[fidx++] = mean1;
        feat[fidx++] = std1;
        feat[fidx++] = mean2;
        feat[fidx++] = std2;
        float max_abs_diff1 = 0, max_abs_diff2 = 0;
        for (int j = 0; j < N_FFT - 1; j++) {
            float ad = fabsf(diff1[j]);
            if (ad > max_abs_diff1) max_abs_diff1 = ad;
        }
        for (int j = 0; j < N_FFT - 2; j++) {
            float ad = fabsf(diff1[j+1] - diff1[j]);
            if (ad > max_abs_diff2) max_abs_diff2 = ad;
        }
        feat[fidx++] = max_abs_diff1;
        feat[fidx++] = max_abs_diff2;
        for (int ki = 0; ki < N_DFT; ki++) {
            float re = 0, im = 0;
            const float *cos_row = cos_mat + (long)ki * N_FFT;
            const float *sin_row = sin_mat + (long)ki * N_FFT;
            for (int j = 0; j < N_FFT; j++) {
                re += xf[j] * cos_row[j];
                im += xf[j] * sin_row[j];
            }
            feat[fidx++] = sqrtf(re*re + im*im);
        }
        if (fidx != N_FEAT) { fprintf(stderr, "feature count mismatch %d != %d\n", fidx, N_FEAT); return 3; }

        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int j = 0; j < N_FEAT; j++) {
            float z = (feat[j] - mean[j]) / std[j];
            for (int c = 0; c < C; c++) {
                scores[c] += z * W[(long)j * C + c];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```