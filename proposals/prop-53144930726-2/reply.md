```hypothesis
Family: label-fftmag. Fixed 64-point real FFT magnitude features (33 bins) followed by logistic regression.
Anomalies (spike, level shift, frequency change) alter the spectrum in ways that magnitude captures well,
and magnitude is translation-invariant, so the model need not learn shift invariance from few samples.
The model has ~4k parameters; inference is two 33×64 matvecs + 33 sqrts + a 33×2 matvec, cheaper than label-linear's
64×256 lookup tables. Failure to beat label-linear would mean anomalies require time-localized features
not visible in global magnitude.
```

```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]          # 64
    N = X_bytes.shape[0]

    # Per-position mean / std on training bytes
    Xf = X_bytes.astype(np.float64)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    inv_std = 1.0 / std
    mean_scaled = mean * inv_std

    # Real DFT matrix (33 x 64) for n=64
    I = np.eye(64, dtype=np.float64)
    F = np.fft.rfft(I, axis=1).T        # (33, 64) complex

    # Fold normalization into DFT: y = F @ (x * inv_std - mean_scaled) = A @ x + b
    A = F * inv_std[None, :]            # (33, 64) complex
    b = -F @ mean_scaled                # (33,) complex

    # Training features: magnitude of complex DFT coefficients
    Y = Xf @ A.T + b                    # (N, 33) complex
    mag = np.abs(Y).astype(np.float32)  # (N, 33)

    # Logistic regression on magnitude features
    n, k = mag.shape
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b_logreg = np.zeros(C, np.float32)
    params = [W, b_logreg]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = mag[idx], y[idx]
            scores = z @ W + b_logreg
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = probs / len(yy)
            gW = z.T @ grad + L2 * W
            gb = grad.sum(axis=0)
            grads = [gW, gb]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Serialize weights
    magic = 0x4646544D  # "FFTM"
    num_features = 33
    out = struct.pack("<4i", magic, d, num_features, C)
    out += A.real.astype("<f4").tobytes()
    out += A.imag.astype("<f4").tobytes()
    out += b.real.astype("<f4").tobytes()
    out += b.imag.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b_logreg.astype("<f4").tobytes()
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x4646544D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], num_features = hd[2], C = hd[3];
    if (d != 64 || num_features != 33 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 16 + 4L * (33L * 64 * 2 + 33 * 2 + 33L * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *ptr = (float *)(hd + 4);
    float *A_re = ptr; ptr += 33 * 64;
    float *A_im = ptr; ptr += 33 * 64;
    float *b_re = ptr; ptr += 33;
    float *b_im = ptr; ptr += 33;
    float *W = ptr; ptr += 33 * C;
    float *b_logreg = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z_re = malloc(33 * sizeof(float));
    float *z_im = malloc(33 * sizeof(float));
    float *mag = malloc(33 * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int f = 0; f < 33; f++) {
            float sum_re = b_re[f];
            float sum_im = b_im[f];
            const float *row_re = A_re + f * 64;
            const float *row_im = A_im + f * 64;
            for (int j = 0; j < 64; j++) {
                float xj = (float)xi[j];
                sum_re += row_re[j] * xj;
                sum_im += row_im[j] * xj;
            }
            z_re[f] = sum_re;
            z_im[f] = sum_im;
            mag[f] = sqrtf(sum_re * sum_re + sum_im * sum_im);
        }
        for (int c = 0; c < C; c++) {
            float sum = b_logreg[c];
            for (int f = 0; f < 33; f++) sum += W[f * C + c] * mag[f];
            scores[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```