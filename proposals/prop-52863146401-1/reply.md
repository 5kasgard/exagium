```hypothesis
Family: label-tsfeat. The anomaly types (spike, level shift, frequency change) manifest in temporal derivatives and spectral content, not individual bytes. 16 handcrafted features (moments, differences, autocorrelations, 5 DFT magnitudes) capture these; a 16-unit ReLU MLP on normalized features adds ~1k FLOPs/item. If dev accuracy doesn't exceed label-linear by >1% or CPU cost exceeds 2×, the approach fails.
```

```python
import json, math, struct, sys

import numpy as np

F = 16
H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(X_bytes):
    n = X_bytes.shape[0]
    X = X_bytes.astype(np.float32) / 255.0 * 8.0 - 4.0
    feats = np.zeros((n, F), dtype=np.float32)

    feats[:, 0] = X.mean(axis=1)
    feats[:, 1] = X.std(axis=1)

    dx = X[:, 1:] - X[:, :-1]
    feats[:, 2] = dx.mean(axis=1)
    feats[:, 3] = dx.std(axis=1)
    feats[:, 4] = np.abs(dx).max(axis=1)

    ddx = dx[:, 1:] - dx[:, :-1]
    feats[:, 5] = ddx.mean(axis=1)
    feats[:, 6] = ddx.std(axis=1)

    x = X
    den = (x * x).sum(axis=1)
    num1 = (x[:, :-1] * x[:, 1:]).sum(axis=1)
    feats[:, 7] = num1 / (den + 1e-8)
    num2 = (x[:, :-2] * x[:, 2:]).sum(axis=1)
    feats[:, 8] = num2 / (den + 1e-8)

    for ki, k in enumerate([1, 2, 3, 4, 8]):
        angles = 2 * np.pi * k * np.arange(64) / 64
        cos_k = np.cos(angles).astype(np.float32)
        sin_k = np.sin(angles).astype(np.float32)
        real = (X * cos_k).sum(axis=1)
        imag = -(X * sin_k).sum(axis=1)
        feats[:, 9 + ki] = np.sqrt(real * real + imag * imag)

    xc = X - feats[:, 0:1]
    std = feats[:, 1:2]
    feats[:, 14] = (xc ** 3).mean(axis=1) / (std ** 3 + 1e-8)
    feats[:, 15] = (xc ** 4).mean(axis=1) / (std ** 4 + 1e-8) - 3.0

    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]

    feats = compute_features(X_bytes)
    n, F_actual = feats.shape
    assert F_actual == F

    rng = np.random.default_rng(SEED)
    feat_mean = feats.mean(axis=0)
    feat_std = feats.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    Z = (feats - feat_mean) / feat_std

    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, y_idx):
        max_logits = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_idx)), y_idx] -= 1.0
        return probs / len(y_idx)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]

            h = z @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2

            g = softmax_grad(logits, yy)

            grad_W2 = h_relu.T @ g + L2 * W2
            grad_b2 = g.sum(axis=0)

            gh = g @ W2.T
            gh[h <= 0] = 0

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

    out = struct.pack("<Iiii", 0x54534654, F, H, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()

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
    uint32_t k = buf[*pos] | (buf[*pos+1]<<8) | (buf[*pos+2]<<16) | ((uint32_t)buf[*pos+3]<<24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, (k>>8)&255, (k>>16)&255, (k>>24)&255};
    fwrite(h, 1, 4, f);
    fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0;
    long N = atol(argv[3]);

    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "weights too small\n"); return 3; }

    uint32_t magic = *(uint32_t*)wb;
    if (magic != 0x54534654) { fprintf(stderr, "bad magic\n"); return 3; }

    int32_t *hd = (int32_t*)(wb + 4);
    int F = hd[0], H = hd[1], C = hd[2];
    if (F != 16 || H != 16 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }

    float *ptr = (float*)(hd + 3);
    float *feat_mean = ptr; ptr += F;
    float *feat_std  = ptr; ptr += F;
    float *W1 = ptr; ptr += F * H;
    float *b1 = ptr; ptr += H;
    float *W2 = ptr; ptr += H * C;
    float *b2 = ptr; ptr += C;

    long expected = 4 + 3*4 + (F + F + F*H + H + H*C + C) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float cos_table[5][64], sin_table[5][64];
    int ks[5] = {1,2,3,4,8};
    for (int ki = 0; ki < 5; ki++) {
        for (int n = 0; n < 64; n++) {
            double angle = 2.0 * M_PI * ks[ki] * n / 64.0;
            cos_table[ki][n] = cos(angle);
            sin_table[ki][n] = sin(angle);
        }
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    long pos = 0;
    float xf[64], dx[63], ddx[62];

    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *rec = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        for (int j = 0; j < 64; j++) xf[j] = rec[j] / 255.0f * 8.0f - 4.0f;

        float feats[16];

        float sum = 0.0f;
        for (int j = 0; j < 64; j++) sum += xf[j];
        float mean = sum / 64.0f;
        feats[0] = mean;

        float sum_sq = 0.0f;
        for (int j = 0; j < 64; j++) { float d = xf[j] - mean; sum_sq += d * d; }
        float variance = sum_sq / 64.0f;
        float std = sqrtf(variance);
        feats[1] = std;

        float sum_dx = 0.0f, max_abs_dx = 0.0f;
        for (int j = 0; j < 63; j++) {
            dx[j] = xf[j+1] - xf[j];
            sum_dx += dx[j];
            float adx = fabsf(dx[j]);
            if (adx > max_abs_dx) max_abs_dx = adx;
        }
        float mean_dx = sum_dx / 63.0f;
        feats[2] = mean_dx;

        float sum_dx_sq = 0.0f;
        for (int j = 0; j < 63; j++) { float d = dx[j] - mean_dx; sum_dx_sq += d * d; }
        feats[3] = sqrtf(sum_dx_sq / 63.0f);
        feats[4] = max_abs_dx;

        float sum_ddx = 0.0f;
        for (int j = 0; j < 62; j++) {
            ddx[j] = dx[j+1] - dx[j];
            sum_ddx += ddx[j];
        }
        float mean_ddx = sum_ddx / 62.0f;
        feats[5] = mean_ddx;

        float sum_ddx_sq = 0.0f;
        for (int j = 0; j < 62; j++) { float d = ddx[j] - mean_ddx; sum_ddx_sq += d * d; }
        feats[6] = sqrtf(sum_ddx_sq / 62.0f);

        float num1 = 0.0f, den = 0.0f;
        for (int j = 0; j < 63; j++) { num1 += xf[j] * xf[j+1]; den += xf[j] * xf[j]; }
        den += xf[63] * xf[63];
        feats[7] = (den != 0.0f) ? num1 / den : 0.0f;

        float num2 = 0.0f;
        for (int j = 0; j < 62; j++) num2 += xf[j] * xf[j+2];
        feats[8] = (den != 0.0f) ? num2 / den : 0.0f;

        for (int ki = 0; ki < 5; ki++) {
            float real = 0.0f, imag = 0.0f;
            for (int j = 0; j < 64; j++) {
                real += xf[j] * cos_table[ki][j];
                imag -= xf[j] * sin_table[ki][j];
            }
            feats[9 + ki] = sqrtf(real*real + imag*imag);
        }

        float sum_cubed = 0.0f, sum_quad = 0.0f;
        for (int j = 0; j < 64; j++) {
            float d = xf[j] - mean;
            float d2 = d * d;
            sum_cubed += d2 * d;
            sum_quad  += d2 * d2;
        }
        feats[14] = (std > 1e-8f) ? (sum_cubed / 64.0f) / (std*std*std) : 0.0f;
        feats[15] = (std > 1e-8f) ? (sum_quad  / 64.0f) / (variance*variance) - 3.0f : 0.0f;

        for (int f = 0; f < F; f++) feats[f] = (feats[f] - feat_mean[f]) / feat_std[f];

        float h[16];
        for (int u = 0; u < H; u++) {
            float val = b1[u];
            for (int f = 0; f < F; f++) val += feats[f] * W1[f * H + u];
            h[u] = val > 0.0f ? val : 0.0f;
        }

        float logits[2];
        for (int c = 0; c < C; c++) {
            float val = b2[c];
            for (int u = 0; u < H; u++) val += h[u] * W2[u * C + c];
            logits[c] = val;
        }

        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```