```hypothesis
Family: fftlin (FFT magnitudes + linear classifier). The anomaly task involves sinusoidal signals with injected spikes, level shifts, or frequency changes. These anomalies alter the frequency spectrum: spikes add broadband energy, level shifts boost DC, frequency changes move the dominant peak. A linear model on FFT magnitudes directly captures these spectral signatures with only 33 features per window. Training is a simple logistic regression (deterministic, fast). Inference computes a 64-point real DFT (precomputed twiddle factors) and a dot product, costing ~2k FLOPs/item. This should beat label-linear (0.9695) by exploiting spectral structure, and match featlog (0.9795) at lower cost. Failure would be if quantization noise obscures spectral features, yielding <=0.97 accuracy.
```

```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x464C5446  # 'FTLF' in little endian

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]
    scale = 8.0 / 255.0
    offset = -4.0
    X = (X_bytes.astype(np.float32) * scale + offset)
    F = d // 2 + 1
    X_fft = np.fft.rfft(X, n=d)
    mag = np.abs(X_fft).astype(np.float32)
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (C, F)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = mag[idx], y[idx]
            logits = z @ W.T + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = (probs / len(yy)).astype(np.float32)
            grad_W = grad.T @ z + L2 * W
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
    hdr = struct.pack('<iiii', MAGIC, d, F, C) + struct.pack('<ff', scale, offset)
    out = hdr + W.astype('<f4').tobytes() + b.astype('<f4').tobytes()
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
    if (nw < 24) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    uint32_t magic = hd[0];
    int d = hd[1];
    int F = hd[2];
    int C = hd[3];
    float *fptr = (float *)(hd + 4);
    float scale = fptr[0];
    float offset = fptr[1];
    const float *W = fptr + 2;
    const float *b = W + (long)C * F;
    if (magic != 0x464C5446) { fprintf(stderr, "bad weights magic\n"); return 3; }
    if (C < 1 || C > 256 || d != 64 || F != 33) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 24 + 4L * C * (F + 1);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float PI = 3.14159265358979323846f;
    float *cos_table = malloc(sizeof(float) * F * d);
    float *sin_table = malloc(sizeof(float) * F * d);
    if (!cos_table || !sin_table) { fprintf(stderr, "alloc failed\n"); return 3; }
    for (int k = 0; k < F; k++) {
        for (int n = 0; n < d; n++) {
            float angle = 2.0f * PI * k * n / d;
            cos_table[k * d + n] = cosf(angle);
            sin_table[k * d + n] = sinf(angle);
        }
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *mag = malloc(sizeof(float) * F);
    float *scores = malloc(sizeof(float) * C);
    float *x_float = malloc(sizeof(float) * d);
    if (!mag || !scores || !x_float) { fprintf(stderr, "alloc failed\n"); return 3; }

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int n = 0; n < d; n++) {
            x_float[n] = xi[n] * scale + offset;
        }
        for (int kk = 0; kk < F; kk++) {
            float real = 0.0f, imag = 0.0f;
            const float *ct = cos_table + kk * d;
            const float *st = sin_table + kk * d;
            for (int n = 0; n < d; n++) {
                real += x_float[n] * ct[n];
                imag -= x_float[n] * st[n];
            }
            mag[kk] = sqrtf(real * real + imag * imag);
        }
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            const float *w = W + (long)c * F;
            for (int kk = 0; kk < F; kk++) {
                sum += w[kk] * mag[kk];
            }
            scores[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(cos_table); free(sin_table); free(mag); free(scores); free(x_float);
    if (x) free(x); free(wb);
    return 0;
}
```