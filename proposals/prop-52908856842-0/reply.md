```hypothesis
featmlp family: 8 handcrafted temporal features (mean, std, max/mean abs 1st/2nd differences, range, asymmetry) fed to a tiny 1-hidden-layer MLP (16 ReLU units). Anomalies (spikes, level shifts, freq changes) create distinct signatures in difference statistics that low-dim features capture; the MLP models non-linear interactions (e.g., spike+shift) better than linear models. Failure: if anomalies are subtler than ±6-8σ or features lack discriminative power, accuracy falls below label-linear (~0.97).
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
    n = X.shape[0]
    Xf = X.astype(np.float32)
    feats = np.zeros((n, 8), dtype=np.float32)
    feats[:, 0] = Xf.mean(axis=1)
    feats[:, 1] = Xf.std(axis=1)
    diff = np.diff(Xf, axis=1)
    feats[:, 2] = np.abs(diff).max(axis=1)
    diff2 = np.diff(diff, axis=1)
    feats[:, 3] = np.abs(diff2).max(axis=1)
    feats[:, 4] = np.abs(diff).mean(axis=1)
    feats[:, 5] = np.abs(diff2).mean(axis=1)
    feats[:, 6] = Xf.max(axis=1) - Xf.min(axis=1)
    feats[:, 7] = (Xf.max(axis=1) + Xf.min(axis=1)) * 0.5 - feats[:, 0]
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]

    Z = extract_features(X)
    n, k = Z.shape
    rng = np.random.default_rng(SEED)
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    Z = ((Z - mu) / sd).astype(np.float32)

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
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            gh = g @ W2.T
            gh[a <= 0] = 0
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    magic = 0x464D4C50
    out = struct.pack("<5i", magic, k, H, C, 0)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x464D4C50) { fprintf(stderr, "bad weights\n"); return 3; }
    int k = hd[1], H = hd[2], C = hd[3];
    if (k != 8 || C != 2 || H != 16) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20 + 8L*k + 4L*k*H + 4L*H + 4L*H*C + 4L*C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + k;
    const float *W1 = sd + k;
    const float *b1 = W1 + (long)k * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[8], hidden[16], logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if (len != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, len); return 3; }

        float sum = 0, sum2 = 0, maxv = -1e9, minv = 1e9;
        for (int j = 0; j < 64; j++) {
            float v = xi[j];
            sum += v; sum2 += v * v;
            if (v > maxv) maxv = v;
            if (v < minv) minv = v;
        }
        float mean = sum / 64.0f;
        float variance = sum2 / 64.0f - mean * mean;
        float std = variance > 0 ? sqrtf(variance) : 1.0f;

        float max_abs_diff = 0, sum_abs_diff = 0;
        float max_abs_diff2 = 0, sum_abs_diff2 = 0;
        float prev = xi[0], prev_diff = 0;
        for (int j = 1; j < 64; j++) {
            float cur = xi[j];
            float diff = cur - prev;
            float adiff = diff >= 0 ? diff : -diff;
            if (adiff > max_abs_diff) max_abs_diff = adiff;
            sum_abs_diff += adiff;
            if (j >= 2) {
                float diff2 = diff - prev_diff;
                float adiff2 = diff2 >= 0 ? diff2 : -diff2;
                if (adiff2 > max_abs_diff2) max_abs_diff2 = adiff2;
                sum_abs_diff2 += adiff2;
            }
            prev_diff = diff;
            prev = cur;
        }
        float mean_abs_diff = sum_abs_diff / 63.0f;
        float mean_abs_diff2 = sum_abs_diff2 / 62.0f;
        float range = maxv - minv;
        float midrange_minus_mean = (maxv + minv) * 0.5f - mean;

        feat[0] = mean; feat[1] = std; feat[2] = max_abs_diff; feat[3] = max_abs_diff2;
        feat[4] = mean_abs_diff; feat[5] = mean_abs_diff2; feat[6] = range; feat[7] = midrange_minus_mean;

        for (int j = 0; j < k; j++) feat[j] = (feat[j] - mu[j]) / sd[j];

        for (int h = 0; h < H; h++) {
            float acc = b1[h];
            for (int j = 0; j < k; j++) acc += feat[j] * W1[(long)j * H + h];
            hidden[h] = acc > 0 ? acc : 0;
        }
        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            for (int h = 0; h < H; h++) acc += hidden[h] * W2[(long)h * C + c];
            logits[c] = acc;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```