```hypothesis
Family: tsfeat_mlp (time-series feature MLP). Extracts 12 statistical/temporal features from each 64-sample window (mean, std, max 1st/2nd diff, zero-crossings, half-window mean/std ratios, autocorr lags 1-2, high-freq energy, skewness, kurtosis), normalizes them, and classifies with a 1-hidden-layer ReLU MLP (16 units). Tailored for the three anomaly types: spikes (max diff), level shifts (half-window means), frequency changes (autocorr/zero-crossings). Should beat linear (0.9695) and approach anofeat (0.9815) at lower cost than CNN. Fails if features insufficiently discriminative or MLP overfits small train set.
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
H = 16
N_FEATURES = 12


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def decode_window(bytes64):
    return (bytes64.astype(np.float32) - 127.5) * (8.0 / 255.0)


def extract_features(X_float):
    n = X_float.shape[0]
    feats = np.zeros((n, N_FEATURES), dtype=np.float32)

    feats[:, 0] = X_float.mean(axis=1)
    feats[:, 1] = X_float.std(axis=1)

    diff1 = X_float[:, 1:] - X_float[:, :-1]
    feats[:, 2] = np.abs(diff1).max(axis=1)

    diff2 = diff1[:, 1:] - diff1[:, :-1]
    feats[:, 3] = np.abs(diff2).max(axis=1)

    demeaned = X_float - feats[:, 0:1]
    signs = np.sign(demeaned)
    zero_cross = ((signs[:, 1:] * signs[:, :-1]) < 0).sum(axis=1)
    feats[:, 4] = zero_cross.astype(np.float32)

    feats[:, 5] = X_float[:, :32].mean(axis=1) - X_float[:, 32:].mean(axis=1)

    std1 = X_float[:, :32].std(axis=1)
    std2 = X_float[:, 32:].std(axis=1)
    feats[:, 6] = std1 / (std2 + 1e-6)

    x = demeaned
    den = (x * x).sum(axis=1) + 1e-6
    feats[:, 7] = (x[:, 1:] * x[:, :-1]).sum(axis=1) / den
    feats[:, 8] = (x[:, 2:] * x[:, :-2]).sum(axis=1) / den

    feats[:, 9] = (diff1 * diff1).sum(axis=1)

    inv_std = 1.0 / (feats[:, 1:2] + 1e-6)
    z = x * inv_std
    feats[:, 10] = (z ** 3).mean(axis=1)
    feats[:, 11] = (z ** 4).mean(axis=1) - 3.0

    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]

    X_float = decode_window(X_bytes)
    Z = extract_features(X_float)

    feat_mean = Z.mean(axis=0).astype(np.float32)
    feat_std = Z.std(axis=0).astype(np.float32)
    feat_std[feat_std < 1e-6] = 1.0
    Z_norm = ((Z - feat_mean) / feat_std).astype(np.float32)

    n, k = Z_norm.shape
    assert k == N_FEATURES

    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_norm[idx], y[idx]

            h = z @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2

            g = softmax_grad(logits, yy)
            grad_W2 = h_relu.T @ g + L2 * W2
            grad_b2 = g.sum(0)
            gh = g @ W2.T
            gh[h <= 0] = 0
            grad_W1 = z.T @ gh + L2 * W1
            grad_b1 = gh.sum(0)

            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    magic = 0x5453464D
    out = struct.pack("<5i", magic, 64, H, C, N_FEATURES)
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x5453464D) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], NF = hd[4];
    if (d != 64 || C != 2 || NF != 12 || H != 16) { fprintf(stderr, "bad weights dims\n"); return 3; }

    long expected = 20 + 4L * (NF * 2 + NF * H + H + H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *feat_mean = (const float *)(hd + 5);
    const float *feat_std = feat_mean + NF;
    const float *W1 = feat_std + NF;
    const float *b1 = W1 + (long)NF * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    float *features = malloc(sizeof(float) * NF);
    float *x_float = malloc(sizeof(float) * d);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) {
            x_float[j] = (xi[j] - 127.5f) * (8.0f / 255.0f);
        }

        float mean = 0;
        for (int j = 0; j < d; j++) mean += x_float[j];
        mean /= d;
        features[0] = mean;

        float var = 0;
        for (int j = 0; j < d; j++) {
            float diff = x_float[j] - mean;
            var += diff * diff;
        }
        var /= d;
        float std = sqrtf(var);
        features[1] = std;

        float diff1[63];
        float max_abs_diff1 = 0;
        for (int j = 0; j < 63; j++) {
            diff1[j] = x_float[j+1] - x_float[j];
            float ad = fabsf(diff1[j]);
            if (ad > max_abs_diff1) max_abs_diff1 = ad;
        }
        features[2] = max_abs_diff1;

        float max_abs_diff2 = 0;
        for (int j = 0; j < 62; j++) {
            float d2 = diff1[j+1] - diff1[j];
            float ad = fabsf(d2);
            if (ad > max_abs_diff2) max_abs_diff2 = ad;
        }
        features[3] = max_abs_diff2;

        int zero_cross = 0;
        float prev_sign = (x_float[0] - mean) >= 0 ? 1.0f : -1.0f;
        for (int j = 1; j < d; j++) {
            float curr_sign = (x_float[j] - mean) >= 0 ? 1.0f : -1.0f;
            if (curr_sign != prev_sign) zero_cross++;
            prev_sign = curr_sign;
        }
        features[4] = (float)zero_cross;

        float mean1 = 0, mean2 = 0;
        for (int j = 0; j < 32; j++) mean1 += x_float[j];
        for (int j = 32; j < 64; j++) mean2 += x_float[j];
        mean1 /= 32; mean2 /= 32;
        features[5] = mean1 - mean2;

        float var1 = 0, var2 = 0;
        for (int j = 0; j < 32; j++) {
            float diff = x_float[j] - mean1;
            var1 += diff * diff;
        }
        for (int j = 32; j < 64; j++) {
            float diff = x_float[j] - mean2;
            var2 += diff * diff;
        }
        var1 /= 32; var2 /= 32;
        float std1 = sqrtf(var1);
        float std2 = sqrtf(var2);
        features[6] = std1 / (std2 + 1e-6f);

        float num1 = 0, num2 = 0, den = 0;
        for (int j = 0; j < d; j++) {
            float xdm = x_float[j] - mean;
            den += xdm * xdm;
        }
        for (int j = 0; j < d-1; j++) {
            num1 += (x_float[j] - mean) * (x_float[j+1] - mean);
        }
        for (int j = 0; j < d-2; j++) {
            num2 += (x_float[j] - mean) * (x_float[j+2] - mean);
        }
        features[7] = num1 / (den + 1e-6f);
        features[8] = num2 / (den + 1e-6f);

        float hf_energy = 0;
        for (int j = 0; j < 63; j++) {
            hf_energy += diff1[j] * diff1[j];
        }
        features[9] = hf_energy;

        float m3 = 0, m4 = 0;
        float inv_std = 1.0f / (std + 1e-6f);
        for (int j = 0; j < d; j++) {
            float z = (x_float[j] - mean) * inv_std;
            float z2 = z * z;
            m3 += z2 * z;
            m4 += z2 * z2;
        }
        m3 /= d;
        m4 /= d;
        features[10] = m3;
        features[11] = m4 - 3.0f;

        for (int f = 0; f < NF; f++) {
            features[f] = (features[f] - feat_mean[f]) / feat_std[f];
        }

        for (int u = 0; u < H; u++) {
            float sum = b1[u];
            for (int f = 0; f < NF; f++) {
                sum += features[f] * W1[(long)f * H + u];
            }
            h[u] = sum > 0 ? sum : 0;
        }

        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < H; u++) {
                sum += h[u] * W2[(long)u * C + c];
            }
            logits[c] = sum;
        }

        unsigned char best = 0;
        if (logits[1] > logits[0]) best = 1;
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```