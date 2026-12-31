```hypothesis
Family: diffmlp (difference-statistic MLP). 12 handcrafted features from 64-sample windows target the three anomaly types: spike (max |diff|, max |diff2|), level shift (half-window mean diff), frequency change (zero-crossing diff, autocorr). A 32-unit ReLU MLP on z-scored features should exceed label-linear (0.9695) and reach >0.98 at ~2k instructions/item. Failure: if feature distributions overlap heavily, accuracy stays near linear baseline.
```
```python
import json, math, struct, sys

import numpy as np

H = 32
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
F = 12  # number of handcrafted features
MAGIC = 0x44464D4C  # "DFML" little-endian


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    Xf = X.astype(np.float32)
    d1 = Xf[:, 1:] - Xf[:, :-1]          # (n, 63)
    d2 = d1[:, 1:] - d1[:, :-1]          # (n, 62)
    centered = Xf - 127.5

    feats = np.zeros((n, F), np.float32)
    feats[:, 0] = Xf.mean(axis=1)                         # mean
    feats[:, 1] = Xf.std(axis=1)                          # std
    feats[:, 2] = np.abs(d1).max(axis=1)                  # max |d1|
    feats[:, 3] = np.abs(d1).mean(axis=1)                 # mean |d1|
    feats[:, 4] = np.abs(d2).max(axis=1)                  # max |d2|
    feats[:, 5] = np.abs(d2).mean(axis=1)                 # mean |d2|
    feats[:, 6] = ((centered[:, 1:] * centered[:, :-1]) < 0).sum(axis=1) / 63.0  # zc rate

    Ex2 = (Xf * Xf).mean(axis=1)
    feats[:, 7] = (Xf[:, :-1] * Xf[:, 1:]).mean(axis=1) / (Ex2 + 1e-8)           # autocorr lag 1
    feats[:, 8] = (Xf[:, :-2] * Xf[:, 2:]).mean(axis=1) / (Ex2 + 1e-8)           # autocorr lag 2

    first, second = Xf[:, :32], Xf[:, 32:]
    feats[:, 9] = first.mean(axis=1) - second.mean(axis=1)                         # mean diff
    zc_f = ((first[:, 1:] - 127.5) * (first[:, :-1] - 127.5) < 0).sum(axis=1) / 31.0
    zc_s = ((second[:, 1:] - 127.5) * (second[:, :-1] - 127.5) < 0).sum(axis=1) / 31.0
    feats[:, 10] = zc_f - zc_s                                                       # zc rate diff
    feats[:, 11] = first.var(axis=1) - second.var(axis=1)                            # var diff
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    feats = extract_features(X_bytes)          # (n, 12)
    n = feats.shape[0]

    f_mean = feats.mean(axis=0)
    f_std = feats.std(axis=0) + 1e-8
    Z = (feats - f_mean) / f_std               # (n, 12)

    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]

            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2

            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)

            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(axis=0)
            gh = g @ W2.T * (a > 0)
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

    out = struct.pack("<4i", MAGIC, F, H, C)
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
    if (nw < 16 || hd[0] != 0x44464D4C) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (F != 12 || H != 32 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (2L * F + (long)F * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 4);
    const float *f_mean = ptr; ptr += F;
    const float *f_std  = ptr; ptr += F;
    const float *W1     = ptr; ptr += (long)F * H;
    const float *b1     = ptr; ptr += H;
    const float *W2     = ptr; ptr += (long)H * C;
    const float *b2     = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[12], hidden[32], logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];

        /* 0: mean */
        float sum = 0;
        for (int j = 0; j < 64; j++) sum += xf[j];
        feat[0] = sum / 64.0f;

        /* 1: std */
        float mean = feat[0], var = 0;
        for (int j = 0; j < 64; j++) { float d = xf[j] - mean; var += d * d; }
        feat[1] = sqrtf(var / 64.0f);

        /* first & second differences */
        float d1[63], d2[62];
        for (int j = 0; j < 63; j++) d1[j] = xf[j + 1] - xf[j];
        for (int j = 0; j < 62; j++) d2[j] = d1[j + 1] - d1[j];

        /* 2: max|d1|, 3: mean|d1| */
        float max1 = 0, s1 = 0;
        for (int j = 0; j < 63; j++) { float a = fabsf(d1[j]); if (a > max1) max1 = a; s1 += a; }
        feat[2] = max1; feat[3] = s1 / 63.0f;

        /* 4: max|d2|, 5: mean|d2| */
        float max2 = 0, s2 = 0;
        for (int j = 0; j < 62; j++) { float a = fabsf(d2[j]); if (a > max2) max2 = a; s2 += a; }
        feat[4] = max2; feat[5] = s2 / 62.0f;

        /* 6: zero-crossing rate */
        int zc = 0;
        for (int j = 0; j < 63; j++) {
            float c1 = xf[j] - 127.5f, c2 = xf[j + 1] - 127.5f;
            if (c1 * c2 < 0) zc++;
        }
        feat[6] = zc / 63.0f;

        /* 7: autocorr lag1, 8: lag2 */
        float Ex2 = 0;
        for (int j = 0; j < 64; j++) Ex2 += xf[j] * xf[j];
        Ex2 /= 64.0f;
        float n1 = 0, n2 = 0;
        for (int j = 0; j < 63; j++) n1 += xf[j] * xf[j + 1];
        for (int j = 0; j < 62; j++) n2 += xf[j] * xf[j + 2];
        feat[7] = (n1 / 63.0f) / (Ex2 + 1e-8f);
        feat[8] = (n2 / 62.0f) / (Ex2 + 1e-8f);

        /* 9: half-window mean diff */
        float sf = 0, ss = 0;
        for (int j = 0; j < 32; j++) sf += xf[j];
        for (int j = 32; j < 64; j++) ss += xf[j];
        feat[9] = sf / 32.0f - ss / 32.0f;

        /* 10: half-window zc-rate diff */
        int zcf = 0, zcs = 0;
        for (int j = 0; j < 31; j++) {
            float c1 = xf[j] - 127.5f, c2 = xf[j + 1] - 127.5f;
            if (c1 * c2 < 0) zcf++;
        }
        for (int j = 32; j < 63; j++) {
            float c1 = xf[j] - 127.5f, c2 = xf[j + 1] - 127.5f;
            if (c1 * c2 < 0) zcs++;
        }
        feat[10] = zcf / 31.0f - zcs / 31.0f;

        /* 11: half-window variance diff */
        float mf = sf / 32.0f, ms = ss / 32.0f;
        float vf = 0, vs = 0;
        for (int j = 0; j < 32; j++) { float d = xf[j] - mf; vf += d * d; }
        for (int j = 32; j < 64; j++) { float d = xf[j] - ms; vs += d * d; }
        feat[11] = vf / 32.0f - vs / 32.0f;

        /* normalize */
        for (int f = 0; f < F; f++) feat[f] = (feat[f] - f_mean[f]) / f_std[f];

        /* hidden layer */
        for (int h = 0; h < H; h++) {
            float acc = b1[h];
            for (int f = 0; f < F; f++) acc += feat[f] * W1[(long)f * H + h];
            hidden[h] = acc > 0 ? acc : 0;
        }

        /* output layer */
        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            for (int h = 0; h < H; h++) acc += hidden[h] * W2[(long)h * C + c];
            logits[c] = acc;
        }

        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```