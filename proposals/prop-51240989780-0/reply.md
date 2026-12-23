```hypothesis
Family: label-anomaly-feat. The task injects three anomaly types (spike ±8σ, level shift +6σ, frequency change) into noisy sinusoids. Hand-crafted features targeting these (max |1st/2nd diff| for spikes, mean/mean-diff for shifts, autocorr lags 1–4 & zero-crossing rate for frequency changes) give strong inductive bias. A 16-feature → 32-ReLU → 2 MLP (610 params) avoids the 16K params of label-linear, reducing overfit on 4000 train samples while modeling non-linear feature interactions. Failure: dev accuracy ≤ label-linear or instr/item not lower.
```
```python
import json, math, struct, sys

import numpy as np

H = 32
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(x):
    xf = x.astype(np.float32)
    f = np.zeros(16, dtype=np.float32)
    f[0] = xf.mean()
    f[1] = xf.std()
    d1 = xf[1:] - xf[:-1]
    f[2] = d1.max()
    f[3] = d1.min()
    f[4] = d1.mean()
    f[5] = d1.std()
    d2 = d1[1:] - d1[:-1]
    f[6] = d2.max()
    f[7] = d2.min()
    x_mean = f[0]
    x_var = f[1] * f[1]
    if x_var == 0:
        f[8] = f[9] = f[10] = f[11] = 0.0
    else:
        for lag, idx in [(1, 8), (2, 9), (3, 10), (4, 11)]:
            if lag < 64:
                num = ((xf[:-lag] - x_mean) * (xf[lag:] - x_mean)).sum()
                f[idx] = num / (64.0 * x_var)
            else:
                f[idx] = 0.0
    signs = np.sign(d1)
    nz = signs[signs != 0]
    if len(nz) > 1:
        f[12] = (nz[:-1] != nz[1:]).sum() / (len(nz) - 1)
    else:
        f[12] = 0.0
    f[13] = xf.max() - xf.min()
    if f[1] > 0:
        f[14] = ((xf - f[0]) ** 3).mean() / (f[1] ** 3)
        f[15] = ((xf - f[0]) ** 4).mean() / (f[1] ** 4) - 3.0
    else:
        f[14] = f[15] = 0.0
    return f


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]
    d = card["input"]["bytes"]
    assert d == 64

    F = np.zeros((n, 16), dtype=np.float32)
    for i in range(n):
        F[i] = compute_features(X_bytes[i])

    feat_mean = F.mean(axis=0)
    feat_std = F.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    Z = (F - feat_mean) / feat_std

    rng = np.random.default_rng(SEED)
    k = 16

    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            logits = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            gh = g @ W2.T
            gh[a <= 0] = 0.0
            grad_W1 = z.T @ gh + L2 * W1
            grad_b1 = gh.sum(0)
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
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

    out = struct.pack("<4i", 0x46454154, d, H, C)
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
    uint32_t k = buf[*pos] | buf[*pos + 1] << 8 | buf[*pos + 2] << 16 | (uint32_t)buf[*pos + 3] << 24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static void compute_features(const unsigned char *x, float *feat) {
    float xf[64];
    for (int i = 0; i < 64; i++) xf[i] = (float)x[i];

    float sum = 0.0f;
    for (int i = 0; i < 64; i++) sum += xf[i];
    feat[0] = sum / 64.0f;

    float var = 0.0f;
    for (int i = 0; i < 64; i++) {
        float d = xf[i] - feat[0];
        var += d * d;
    }
    var /= 64.0f;
    feat[1] = sqrtf(var);

    float d1[63];
    for (int i = 0; i < 63; i++) d1[i] = xf[i + 1] - xf[i];

    float max_d1 = d1[0], min_d1 = d1[0], sum_d1 = 0.0f;
    for (int i = 0; i < 63; i++) {
        if (d1[i] > max_d1) max_d1 = d1[i];
        if (d1[i] < min_d1) min_d1 = d1[i];
        sum_d1 += d1[i];
    }
    feat[2] = max_d1;
    feat[3] = min_d1;
    feat[4] = sum_d1 / 63.0f;

    float var_d1 = 0.0f;
    for (int i = 0; i < 63; i++) {
        float d = d1[i] - feat[4];
        var_d1 += d * d;
    }
    var_d1 /= 63.0f;
    feat[5] = sqrtf(var_d1);

    float d2[62];
    for (int i = 0; i < 62; i++) d2[i] = d1[i + 1] - d1[i];

    float max_d2 = d2[0], min_d2 = d2[0];
    for (int i = 1; i < 62; i++) {
        if (d2[i] > max_d2) max_d2 = d2[i];
        if (d2[i] < min_d2) min_d2 = d2[i];
    }
    feat[6] = max_d2;
    feat[7] = min_d2;

    if (var == 0.0f) {
        feat[8] = feat[9] = feat[10] = feat[11] = 0.0f;
    } else {
        for (int lag = 1; lag <= 4; lag++) {
            float num = 0.0f;
            for (int i = 0; i < 64 - lag; i++) {
                num += (xf[i] - feat[0]) * (xf[i + lag] - feat[0]);
            }
            feat[8 + lag - 1] = num / (64.0f * var);
        }
    }

    int nz_count = 0;
    float nz_signs[63];
    for (int i = 0; i < 63; i++) {
        if (d1[i] > 0) nz_signs[nz_count++] = 1.0f;
        else if (d1[i] < 0) nz_signs[nz_count++] = -1.0f;
    }
    if (nz_count > 1) {
        int crossings = 0;
        for (int i = 0; i < nz_count - 1; i++) {
            if (nz_signs[i] != nz_signs[i + 1]) crossings++;
        }
        feat[12] = (float)crossings / (float)(nz_count - 1);
    } else {
        feat[12] = 0.0f;
    }

    float min_x = xf[0], max_x = xf[0];
    for (int i = 1; i < 64; i++) {
        if (xf[i] < min_x) min_x = xf[i];
        if (xf[i] > max_x) max_x = xf[i];
    }
    feat[13] = max_x - min_x;

    if (feat[1] > 0.0f) {
        float m3 = 0.0f;
        for (int i = 0; i < 64; i++) {
            float d = xf[i] - feat[0];
            m3 += d * d * d;
        }
        m3 /= 64.0f;
        feat[14] = m3 / (feat[1] * feat[1] * feat[1]);
    } else {
        feat[14] = 0.0f;
    }

    if (feat[1] > 0.0f) {
        float m4 = 0.0f;
        for (int i = 0; i < 64; i++) {
            float d = xf[i] - feat[0];
            float d2 = d * d;
            m4 += d2 * d2;
        }
        m4 /= 64.0f;
        feat[15] = m4 / (var * var) - 3.0f;
    } else {
        feat[15] = 0.0f;
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);

    if (nw < 16 || hd[0] != 0x46454154) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 64 || H != 32 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }

    long expected = 16 + 128 + 64L * H + 4L * H + 8L * H + 8;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *feat_mean = p; p += 16;
    const float *feat_std = p; p += 16;
    const float *W1 = p; p += 16 * H;
    const float *b1 = p; p += H;
    const float *W2 = p; p += H * C;
    const float *b2 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16];
    float *hidden = malloc(sizeof(float) * H);
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        compute_features(xi, feat);

        for (int j = 0; j < 16; j++) {
            feat[j] = (feat[j] - feat_mean[j]) / feat_std[j];
        }

        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int j = 0; j < 16; j++) {
                sum += feat[j] * W1[j * H + h];
            }
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) {
                sum += hidden[h] * W2[h * C + c];
            }
            scores[c] = sum;
        }

        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```