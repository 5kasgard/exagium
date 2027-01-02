```hypothesis
Family featstat: 16 hand-crafted statistical features (mean, std, diff stats, half-window splits, autocorrelations) capturing spike, level-shift, and frequency-change anomalies, fed to a tiny 16-unit ReLU MLP. Expects >0.97 accuracy at ~300 FLOPs/item. Fails if anomalies need learned filters beyond these statistics.
```

```python
import json, math, struct, sys

import numpy as np

H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):
    n, d = X.shape
    assert d == 64
    f = np.zeros((n, 16), dtype=np.float32)
    x = (X.astype(np.float32) - 127.5) / 127.5
    # 0: mean, 1: std
    f[:, 0] = x.mean(axis=1)
    f[:, 1] = x.std(axis=1)
    # first diff
    dx = x[:, 1:] - x[:, :-1]
    f[:, 2] = dx.mean(axis=1)
    f[:, 3] = dx.std(axis=1)
    f[:, 4] = np.abs(dx).max(axis=1)
    # second diff
    d2x = dx[:, 1:] - dx[:, :-1]
    f[:, 5] = d2x.mean(axis=1)
    f[:, 6] = d2x.std(axis=1)
    f[:, 7] = np.abs(d2x).max(axis=1)
    # half-window stats
    f[:, 8] = x[:, :32].mean(axis=1)
    f[:, 9] = x[:, 32:].mean(axis=1)
    f[:, 10] = x[:, :32].std(axis=1)
    f[:, 11] = x[:, 32:].std(axis=1)
    # autocorrelations
    xx = (x * x).sum(axis=1) + 1e-8
    f[:, 12] = (x[:, :-1] * x[:, 1:]).sum(axis=1) / xx
    f[:, 13] = (x[:, :-2] * x[:, 2:]).sum(axis=1) / xx
    f[:, 14] = (x[:, :-3] * x[:, 3:]).sum(axis=1) / xx
    # acf1 difference between halves
    acf1_first = (x[:, :31] * x[:, 1:32]).sum(axis=1) / ((x[:, :32] * x[:, :32]).sum(axis=1) + 1e-8)
    acf1_second = (x[:, 32:63] * x[:, 33:]).sum(axis=1) / ((x[:, 32:] * x[:, 32:]).sum(axis=1) + 1e-8)
    f[:, 15] = acf1_first - acf1_second
    return f


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    Z = extract_features(X)
    n, k = Z.shape
    assert k == 16

    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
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
            probs = np.exp(logits)
            probs /= probs.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)

            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(0)
            gh = g @ W2.T
            gh[a <= 0] = 0
            grad_W1 = z.T @ gh + L2 * W1
            grad_b1 = gh.sum(0)

            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    magic = 0x46535431  # FST1
    out = struct.pack("<4i", magic, k, H, C)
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
    if (nw < 16 || hd[0] != 0x46535431) { fprintf(stderr, "bad weights\n"); return 3; }
    int k = hd[1], H = hd[2], C = hd[3];
    if (C != 2 || k != 16 || H != 16) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16 + 4L * ((long)k * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *W1 = (const float *)(hd + 4);
    const float *b1 = W1 + (long)k * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    float f[16];

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if (len != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, len); return 3; }

        float sum = 0, sum2 = 0;
        for (int j = 0; j < 64; j++) {
            float v = (xi[j] - 127.5f) / 127.5f;
            sum += v;
            sum2 += v * v;
        }
        float mean = sum / 64.0f;
        float std = sqrtf(fmaxf(0.0f, sum2 / 64.0f - mean * mean));
        f[0] = mean; f[1] = std;

        float dx_sum = 0, dx_sum2 = 0, dx_maxabs = 0;
        float prev = (xi[0] - 127.5f) / 127.5f;
        for (int j = 1; j < 64; j++) {
            float v = (xi[j] - 127.5f) / 127.5f;
            float d = v - prev;
            dx_sum += d;
            dx_sum2 += d * d;
            float ad = fabsf(d);
            if (ad > dx_maxabs) dx_maxabs = ad;
            prev = v;
        }
        float dx_mean = dx_sum / 63.0f;
        float dx_std = sqrtf(fmaxf(0.0f, dx_sum2 / 63.0f - dx_mean * dx_mean));
        f[2] = dx_mean; f[3] = dx_std; f[4] = dx_maxabs;

        float d2x_sum = 0, d2x_sum2 = 0, d2x_maxabs = 0;
        float dx_prev = (xi[1] - 127.5f) / 127.5f - (xi[0] - 127.5f) / 127.5f;
        for (int j = 2; j < 64; j++) {
            float v = (xi[j] - 127.5f) / 127.5f;
            float v_prev = (xi[j-1] - 127.5f) / 127.5f;
            float dx = v - v_prev;
            float d2 = dx - dx_prev;
            d2x_sum += d2;
            d2x_sum2 += d2 * d2;
            float ad2 = fabsf(d2);
            if (ad2 > d2x_maxabs) d2x_maxabs = ad2;
            dx_prev = dx;
        }
        float d2x_mean = d2x_sum / 62.0f;
        float d2x_std = sqrtf(fmaxf(0.0f, d2x_sum2 / 62.0f - d2x_mean * d2x_mean));
        f[5] = d2x_mean; f[6] = d2x_std; f[7] = d2x_maxabs;

        float sum_first = 0, sum2_first = 0, sum_second = 0, sum2_second = 0;
        for (int j = 0; j < 32; j++) {
            float v = (xi[j] - 127.5f) / 127.5f;
            sum_first += v; sum2_first += v * v;
        }
        for (int j = 32; j < 64; j++) {
            float v = (xi[j] - 127.5f) / 127.5f;
            sum_second += v; sum2_second += v * v;
        }
        f[8] = sum_first / 32.0f;
        f[9] = sum_second / 32.0f;
        f[10] = sqrtf(fmaxf(0.0f, sum2_first / 32.0f - f[8]*f[8]));
        f[11] = sqrtf(fmaxf(0.0f, sum2_second / 32.0f - f[9]*f[9]));

        float xx = sum2 + 1e-8f;
        float acf1 = 0, acf2 = 0, acf3 = 0;
        for (int j = 0; j < 63; j++) {
            float v1 = (xi[j] - 127.5f) / 127.5f;
            float v2 = (xi[j+1] - 127.5f) / 127.5f;
            acf1 += v1 * v2;
        }
        for (int j = 0; j < 62; j++) {
            float v1 = (xi[j] - 127.5f) / 127.5f;
            float v2 = (xi[j+2] - 127.5f) / 127.5f;
            acf2 += v1 * v2;
        }
        for (int j = 0; j < 61; j++) {
            float v1 = (xi[j] - 127.5f) / 127.5f;
            float v2 = (xi[j+3] - 127.5f) / 127.5f;
            acf3 += v1 * v2;
        }
        f[12] = acf1 / xx;
        f[13] = acf2 / xx;
        f[14] = acf3 / xx;

        float acf1_first = 0, xx_first = 0;
        for (int j = 0; j < 31; j++) {
            float v1 = (xi[j] - 127.5f) / 127.5f;
            float v2 = (xi[j+1] - 127.5f) / 127.5f;
            acf1_first += v1 * v2;
            xx_first += v1 * v1;
        }
        float v31 = (xi[31] - 127.5f) / 127.5f;
        xx_first += v31 * v31;
        float acf1_second = 0, xx_second = 0;
        for (int j = 32; j < 63; j++) {
            float v1 = (xi[j] - 127.5f) / 127.5f;
            float v2 = (xi[j+1] - 127.5f) / 127.5f;
            acf1_second += v1 * v2;
            xx_second += v1 * v1;
        }
        float v63 = (xi[63] - 127.5f) / 127.5f;
        xx_second += v63 * v63;
        f[15] = (acf1_first / (xx_first + 1e-8f)) - (acf1_second / (xx_second + 1e-8f));

        for (int u = 0; u < H; u++) {
            float acc = b1[u];
            for (int j = 0; j < k; j++) acc += f[j] * W1[(long)j * H + u];
            h[u] = acc > 0.0f ? acc : 0.0f;
        }
        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            for (int u = 0; u < H; u++) acc += h[u] * W2[(long)u * C + c];
            logits[c] = acc;
        }
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```