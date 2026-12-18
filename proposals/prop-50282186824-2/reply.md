```hypothesis
Family: label-fftlin (FFT features + linear classifier). The anomalies (spike, level shift, frequency change) alter the spectral content of the 64-sample sinusoids. A linear model on FFT magnitudes (33 bins) should separate classes better than per-byte linear models because it captures global frequency shifts and local spikes as broadband energy. If dev accuracy does not beat label-linear, it suggests quantization destroys too much spectral information or anomalies are not linearly separable in the magnitude spectrum.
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

def records(path):
    data = open(path, "rb").read()
    out = []
    i = 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]

    # Convert bytes to float: (byte/255)*8 - 4
    X = (X_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0

    # Real FFT magnitudes (64-point -> 33 bins)
    fft = np.fft.rfft(X, axis=1)
    mag = np.abs(fft).astype(np.float32)

    # Per-feature z-score
    mean = mag.mean(axis=0)
    std = mag.std(axis=0)
    std[std == 0] = 1.0
    Z = (mag - mean) / std
    num_features = Z.shape[1]

    # Linear model with Adam
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (num_features, C)) * math.sqrt(6.0 / num_features)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z, yy = Z[idx], y[idx]
            scores = z @ W + b
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = probs / len(yy)
            grad_W = z.T @ grad + L2 * W
            grad_b = grad.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    magic = 0x4646544C  # "LTTF"
    H = 0
    out = struct.pack("<4i", magic, num_features, H, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

/* 64-point complex FFT (radix-2, iterative, in-place) */
static void fft64(float *re, float *im) {
    static int rev[64];
    static float cos_tbl[64], sin_tbl[64];
    static int init = 0;
    if (!init) {
        for (int i = 0; i < 64; i++) {
            int r = 0;
            for (int j = 0; j < 6; j++) if (i & (1<<j)) r |= 1<<(5-j);
            rev[i] = r;
        }
        for (int k = 0; k < 64; k++) {
            cos_tbl[k] = cosf(-2 * M_PI * k / 64);
            sin_tbl[k] = sinf(-2 * M_PI * k / 64);
        }
        init = 1;
    }
    /* bit-reverse permutation */
    for (int i = 0; i < 64; i++) {
        int j = rev[i];
        if (i < j) {
            float tr = re[i]; re[i] = re[j]; re[j] = tr;
            float ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    /* iterative FFT */
    for (int len = 2; len <= 64; len <<= 1) {
        int half = len >> 1;
        int step = 64 / len;
        for (int i = 0; i < 64; i += len) {
            for (int j = 0; j < half; j++) {
                int k = j * step;
                float wr = cos_tbl[k];
                float wi = sin_tbl[k];
                float u_re = re[i+j];
                float u_im = im[i+j];
                float v_re = re[i+j+half] * wr - im[i+j+half] * wi;
                float v_im = re[i+j+half] * wi + im[i+j+half] * wr;
                re[i+j] = u_re + v_re;
                im[i+j] = u_im + v_im;
                re[i+j+half] = u_re - v_re;
                im[i+j+half] = u_im - v_im;
            }
        }
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x4646544C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int num_features = hd[1], H = hd[2], C = hd[3];
    if (C != 2 || H != 0 || num_features != 33) { fprintf(stderr, "bad weights header\n"); return 3; }
    long expected = 16L + 4L*num_features*2 + 4L*num_features*C + 4L*C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std  = mean + num_features;
    const float *W    = std + num_features;
    const float *b    = W + (long)num_features * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float re[64], im[64];
    float feat[33];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        /* convert bytes to float */
        for (int j = 0; j < 64; j++) {
            re[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;
            im[j] = 0.0f;
        }
        fft64(re, im);
        /* magnitudes of first 33 bins */
        for (int b = 0; b < 33; b++) {
            float m = sqrtf(re[b]*re[b] + im[b]*im[b]);
            feat[b] = (m - mean[b]) / std[b];
        }
        /* linear classifier */
        scores[0] = b[0]; scores[1] = b[1];
        for (int f = 0; f < num_features; f++) {
            scores[0] += feat[f] * W[f*C + 0];
            scores[1] += feat[f] * W[f*C + 1];
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```