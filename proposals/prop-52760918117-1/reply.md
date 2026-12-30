```hypothesis
The anomalies (spike, level shift, frequency change) manifest as global statistical deviations in the 64-sample windows rather than position-specific patterns. A small MLP on 8 handcrafted temporal features (mean, std, min, max, mean|diff|, max|diff|, zero-crossing rate, lag-1 autocorrelation) captures these deviations with ~180 weights vs 128 for label-linear, but with temporal context. It should beat label-linear on dev accuracy; if it doesn't, the anomalies are better detected by per-position z-scores.
```
```python
import json, math, struct, sys

import numpy as np

N_FEATS = 8
N_HIDDEN = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x4C4D4647  # 'LMFG'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def dequantize(bytes_arr):
    # (x+4)/8*255 rounded and clipped to 0..255  ->  x = byte/255*8 - 4
    return (bytes_arr.astype(np.float32) / 255.0) * 8.0 - 4.0

def compute_features(X_bytes):
    # X_bytes: (n, 64) uint8
    n = X_bytes.shape[0]
    feats = np.zeros((n, N_FEATS), dtype=np.float32)
    for i in range(n):
        x = dequantize(X_bytes[i])
        feats[i, 0] = x.mean()
        feats[i, 1] = x.std()
        feats[i, 2] = x.min()
        feats[i, 3] = x.max()
        diff = np.diff(x)
        adiff = np.abs(diff)
        feats[i, 4] = adiff.mean()
        feats[i, 5] = adiff.max()
        # zero crossing rate
        zc = np.sum((x[:-1] * x[1:]) < 0)
        feats[i, 6] = zc / 63.0
        # lag-1 autocorrelation
        if feats[i, 1] > 1e-6:
            feats[i, 7] = np.corrcoef(x[:-1], x[1:])[0, 1]
        else:
            feats[i, 7] = 0.0
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    rng = np.random.default_rng(SEED)
    Z = compute_features(X_bytes)  # (n, 8)
    # normalize features
    f_mean = Z.mean(axis=0)
    f_std = Z.std(axis=0)
    f_std[f_std == 0] = 1.0
    Z = (Z - f_mean) / f_std
    Z = Z.astype(np.float32)

    n, k = Z.shape
    assert k == N_FEATS

    # init weights
    W1 = (rng.uniform(-1, 1, (k, N_HIDDEN)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(N_HIDDEN, np.float32)
    W2 = (rng.uniform(-1, 1, (N_HIDDEN, C)) * math.sqrt(6.0 / N_HIDDEN)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            h = z @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2
            g = softmax_grad(logits, yy)
            gh = (g @ W2.T) * (h > 0)
            grads = [
                z.T @ gh + L2 * W1,
                gh.sum(0),
                h_relu.T @ g + L2 * W2,
                g.sum(0)
            ]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # pack weights: magic, n_feats, n_hidden, n_classes, f_mean, f_std, W1, b1, W2, b2
    out = struct.pack("<4i", MAGIC, N_FEATS, N_HIDDEN, C)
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x4C4D4647) { fprintf(stderr, "bad magic\n"); return 3; }
    int n_feats = hd[1], n_hidden = hd[2], C = hd[3];
    if (n_feats != 8 || n_hidden != 16 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }

    const float *ptr = (const float *)(hd + 4);
    const float *f_mean = ptr; ptr += n_feats;
    const float *f_std = ptr; ptr += n_feats;
    const float *W1 = ptr; ptr += n_feats * n_hidden;
    const float *b1 = ptr; ptr += n_hidden;
    const float *W2 = ptr; ptr += n_hidden * C;
    const float *b2 = ptr;

    size_t expected = 16 + 4 * (n_feats * 2 + n_feats * n_hidden + n_hidden + n_hidden * C + C);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feats[8], hidden[16], logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // dequantize and compute features in one pass
        float sum = 0, sum2 = 0, minv = 1e9, maxv = -1e9;
        float prev = (xi[0] / 255.0f) * 8.0f - 4.0f;
        sum += prev; sum2 += prev * prev;
        minv = fminf(minv, prev); maxv = fmaxf(maxv, prev);
        float sum_adiff = 0, max_adiff = 0, zc = 0, autocorr_num = 0;

        for (int j = 1; j < 64; j++) {
            float cur = (xi[j] / 255.0f) * 8.0f - 4.0f;
            sum += cur; sum2 += cur * cur;
            minv = fminf(minv, cur); maxv = fmaxf(maxv, cur);
            float diff = cur - prev;
            float adiff = fabsf(diff);
            sum_adiff += adiff;
            if (adiff > max_adiff) max_adiff = adiff;
            if (prev * cur < 0) zc += 1.0f;
            autocorr_num += prev * cur;
            prev = cur;
        }
        float mean = sum / 64.0f;
        float variance = sum2 / 64.0f - mean * mean;
        float std = variance > 0 ? sqrtf(variance) : 0.0f;

        feats[0] = (mean - f_mean[0]) / f_std[0];
        feats[1] = (std - f_mean[1]) / f_std[1];
        feats[2] = (minv - f_mean[2]) / f_std[2];
        feats[3] = (maxv - f_mean[3]) / f_std[3];
        feats[4] = ((sum_adiff / 63.0f) - f_mean[4]) / f_std[4];
        feats[5] = (max_adiff - f_mean[5]) / f_std[5];
        feats[6] = ((zc / 63.0f) - f_mean[6]) / f_std[6];
        float autocorr = (std > 1e-6) ? (autocorr_num / 63.0f - mean * mean) / (std * std) : 0.0f;
        feats[7] = (autocorr - f_mean[7]) / f_std[7];

        // hidden layer: ReLU(feats @ W1 + b1)
        for (int h = 0; h < n_hidden; h++) {
            float acc = b1[h];
            for (int f = 0; f < n_feats; f++) acc += feats[f] * W1[f * n_hidden + h];
            hidden[h] = acc > 0 ? acc : 0;
        }
        // output layer
        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            for (int h = 0; h < n_hidden; h++) acc += hidden[h] * W2[h * C + c];
            logits[c] = acc;
        }
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```