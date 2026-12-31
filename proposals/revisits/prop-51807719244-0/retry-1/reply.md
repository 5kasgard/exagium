```hypothesis
Family: label-fourier — a fixed feature extractor + logistic head, with the features computed in C at inference time.
The card says each window is a noisy single sinusoid (quantized bytes); anomalies inject a spike, a level shift, or a
frequency change. All three inject extra energy outside the "one clean sinusoid + noise" model, so a 64-point DFT
magnitude spectrum (32 log-power bins) plus four time-domain statistics (max |x|, max |second difference| for spikes,
half-window mean gap for level shifts, std) is a near-sufficient statistic. A small standardized logistic head on these
36 features should separate the 10% anomalous windows far better than a linear model on raw z-scored bytes, and it
costs only ~4k flops per item (32 bins x 64 samples), likely below label-linear's 64x256 table walk.
Training is deterministic full-batch Adam (fixed seed, no shuffling), so reproduce gives byte-identical weights.
Failure signature: if dev accuracy of label-fourier is <= label-linear (or the checker rejects the weights-format
size validation), the spectral features are not capturing the injected anomaly types and the family should be dropped.
```

```python
"""label-fourier: DFT-magnitude + time-statistic features with a logistic head for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, full-batch Adam, single thread)
Features per 64-byte window (x = byte/255*8-4): log1p(|rFFT bin k|) for k=1..32, max|x|, max|second difference|,
|mean(first half)-mean(second half)|, std. Standardized with training mu/sd, then softmax logistic regression.
Weights format: int32 magic 0x314E4146, F, C; float32 mu[F], sd[F], W[F*C] (feature-major, class-minor), b[C]."""
import json, struct, sys

import numpy as np

SEED, EPOCHS, LR, L2 = 1, 400, 0.05, 1e-4
MAGIC = 0x314E4146


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(Xb):
    x = Xb.astype(np.float64) / 255.0 * 8.0 - 4.0
    S = np.fft.rfft(x, axis=1)
    mag = np.sqrt(S.real ** 2 + S.imag ** 2)[:, 1:33]
    f_spec = np.log1p(mag)
    f_max = np.abs(x).max(axis=1, keepdims=True)
    d2 = x[:, 2:] - 2.0 * x[:, 1:-1] + x[:, :-2]
    f_d2 = np.abs(d2).max(axis=1, keepdims=True)
    f_half = np.abs(x[:, :32].mean(axis=1, keepdims=True) - x[:, 32:].mean(axis=1, keepdims=True))
    f_std = x.std(axis=1, keepdims=True)
    return np.hstack([f_spec, f_max, f_d2, f_half, f_std])


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    Xb = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F = feats(Xb)
    mu, sd = F.mean(axis=0), F.std(axis=0)
    sd[sd == 0] = 1.0
    Z = ((F - mu) / sd).astype(np.float64)
    n = Z.shape[0]
    Y = np.zeros((n, C), np.float64)
    Y[np.arange(n), y] = 1.0
    rng = np.random.default_rng(SEED)
    W = np.zeros((F.shape[1], C), np.float64)
    b = np.zeros(C, np.float64)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    for t in range(1, EPOCHS + 1):
        S = Z @ W + b
        S -= S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / n
        gW = Z.T @ G + L2 * W
        gb = G.sum(axis=0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    Fd = F.shape[1]
    out = struct.pack("<3i", MAGIC, Fd, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-fourier: ./infer weights.bin in.rec N
 * Recomputes the training features in C (32 log DFT magnitudes + 4 time stats), standardizes with stored
 * mu/sd, scores with a linear head, writes the argmax class as a one-byte record per input record.
 * Weights: int32 magic 0x314E4146, F, C; float32 mu[F], sd[F], W[F*C], b[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define BINS 32
#define TSTATS 4
#define MAXD 4096

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (!b) { fprintf(stderr, "oom\n"); exit(3); }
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, F, C;
    memcpy(&magic, wb, 4); memcpy(&F, wb + 4, 4); memcpy(&C, wb + 8, 4);
    if (magic != 0x314E4146 || F != BINS + TSTATS || C < 2 || C > 256 ||
        nw != 12L + 4L * (2L * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 12);
    const float *sd = mu + F;
    const float *W = sd + F;
    const float *B = W + (long)F * C;

    /* cos/sin tables for DFT bins 1..32 over 64 samples */
    static double ct[BINS][64], st[BINS][64];
    for (int k = 0; k < BINS; k++)
        for (int i = 0; i < 64; i++) {
            double a = 2.0 * M_PI * (k + 1) * i / 64.0;
            ct[k][i] = cos(a); st[k][i] = sin(a);
        }

    double x[64], fe[BINS + TSTATS];
    unsigned char *inp = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(inp, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        double sum = 0.0, sumsq = 0.0;
        for (int j = 0; j < 64; j++) {
            x[j] = (double)xi[j] / 255.0 * 8.0 - 4.0;
            sum += x[j]; sumsq += x[j] * x[j];
        }
        double mean = sum / 64.0;
        double var = sumsq / 64.0 - mean * mean;
        if (var < 0.0) var = 0.0;
        fe[BINS + 3] = sqrt(var);
        double fmax = 0.0, fd2 = 0.0, fh;
        for (int j = 0; j < 64; j++) if (fabs(x[j]) > fmax) fmax = fabs(x[j]);
        for (int j = 1; j < 63; j++) {
            double d = fabs(x[j + 1] - 2.0 * x[j] + x[j - 1]);
            if (d > fd2) fd2 = d;
        }
        double m1 = 0.0, m2 = 0.0;
        for (int j = 0; j < 32; j++) { m1 += x[j]; m2 += x[j + 32]; }
        fh = fabs(m1 / 32.0 - m2 / 32.0);
        fe[BINS] = fmax; fe[BINS + 1] = fd2; fe[BINS + 2] = fh;
        for (int b = 0; b < BINS; b++) {
            double re = 0.0, im = 0.0;
            for (int j = 0; j < 64; j++) { re += x[j] * ct[b][j]; im += x[j] * st[b][j]; }
            double mag = sqrt(re * re + im * im);
            fe[b] = log1p(mag);
        }
        int best = 0;
        double bests = -HUGE_VAL;
        for (int c = 0; c < C; c++) {
            double s = B[c];
            for (int f = 0; f < F; f++)
                s += (double)W[(long)f * C + c] * ((fe[f] - (double)mu[f]) / (double)sd[f]);
            if (s > bests) { bests = s; best = c; }
        }
        unsigned char cls = (unsigned char)best;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(&cls, 1, 1, stdout);
    }
    return 0;
}
```