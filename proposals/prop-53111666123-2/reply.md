```hypothesis
Family: statnet — statistical feature extractor + tiny 1-hidden-layer MLP (16→16→2).
Why: Anomalies (spike, level shift, frequency change) in 64-sample quantized sinusoids are
captured by low-order moments and difference statistics. 16 handcrafted features (mean,
variance, skew, kurtosis, min, max, range, 1st/2nd diff stats, autocorr lags 1–2, zero-
crossings, energy) compress the 64-byte window losslessly for this task. A 16-unit ReLU
MLP on top adds non-linearity for the spike/shift/frequency decision boundary. Expected
dev accuracy >0.98 at ~2500 instructions/item (well below label-linear's 0.9695 at 4433).
Failure signal: dev accuracy ≤0.97 or instructions >5000.
```
```python
import json, math, struct, sys

import numpy as np

H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
N_FEAT = 16
MAGIC = 0x53544E31  # "STN1"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def dequantize(bytes_arr):
    # (x+4)/8*255 -> x = byte/255*8 - 4
    return (bytes_arr.astype(np.float32) * (8.0 / 255.0) - 4.0)

def extract_features(X_bytes):
    # X_bytes: (n, 64) uint8
    n = X_bytes.shape[0]
    feats = np.zeros((n, N_FEAT), dtype=np.float32)
    for i in range(n):
        x = dequantize(X_bytes[i])
        mean = x.mean()
        var = ((x - mean) ** 2).mean()
        std = math.sqrt(var) if var > 0 else 1.0
        diff1 = x[1:] - x[:-1]          # 63
        diff2 = x[2:] - 2*x[1:-1] + x[:-2]  # 62
        centered = x - mean
        # 0 mean
        feats[i, 0] = mean
        # 1 variance
        feats[i, 1] = var
        # 2 skewness
        feats[i, 2] = ((centered ** 3).mean() / (std ** 3)) if var > 0 else 0.0
        # 3 kurtosis (excess)
        feats[i, 3] = ((centered ** 4).mean() / (var ** 2) - 3.0) if var > 0 else 0.0
        # 4 min
        feats[i, 4] = x.min()
        # 5 max
        feats[i, 5] = x.max()
        # 6 range
        feats[i, 6] = feats[i, 5] - feats[i, 4]
        # 7 mean |diff1|
        feats[i, 7] = np.abs(diff1).mean()
        # 8 std diff1
        m1 = diff1.mean()
        feats[i, 8] = math.sqrt(((diff1 - m1) ** 2).mean())
        # 9 max |diff1|
        feats[i, 9] = np.abs(diff1).max()
        # 10 autocorr lag 1
        if var > 0:
            feats[i, 10] = (centered[:-1] * centered[1:]).mean() / var
        else:
            feats[i, 10] = 0.0
        # 11 autocorr lag 2
        if var > 0:
            feats[i, 11] = (centered[:-2] * centered[2:]).mean() / var
        else:
            feats[i, 11] = 0.0
        # 12 zero crossing rate of centered
        zc = ((centered[:-1] * centered[1:]) < 0).sum()
        feats[i, 12] = zc / 63.0
        # 13 mean |diff2|
        feats[i, 13] = np.abs(diff2).mean()
        # 14 energy (mean square)
        feats[i, 14] = (x ** 2).mean()
        # 15 peak-to-RMS (max|x| / sqrt(energy))
        rms = math.sqrt(feats[i, 14]) if feats[i, 14] > 0 else 1.0
        feats[i, 15] = np.abs(x).max() / rms
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2 and X_bytes.shape[1] == 64

    rng = np.random.default_rng(SEED)
    Z = extract_features(X_bytes)  # (n, 16)
    # z-score features on training set
    f_mean = Z.mean(axis=0)
    f_std = Z.std(axis=0)
    f_std[f_std == 0] = 1.0
    Z = (Z - f_mean) / f_std
    Z = Z.astype(np.float32)

    n, k = Z.shape  # k == 16
    # init weights
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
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
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # forward
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            g = softmax_grad(logits, yy)
            # backward
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(0)
            gh = (g @ W2.T) * (a > 0)
            grad_W1 = z.T @ gh + L2 * W1
            grad_b1 = gh.sum(0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights: magic, n_feat, H, C, f_mean[16], f_std[16], W1[16*16], b1[16], W2[16*2], b2[2]
    out = struct.pack("<4i", MAGIC, N_FEAT, H, C)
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
    if (nw < 16 || hd[0] != 0x53544E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_feat = hd[1], H = hd[2], C = hd[3];
    if (n_feat != 16 || H != 16 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (n_feat * 2 + n_feat * H + H + H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 4);
    const float *f_mean = ptr; ptr += n_feat;
    const float *f_std  = ptr; ptr += n_feat;
    const float *W1 = ptr; ptr += n_feat * H;
    const float *b1 = ptr; ptr += H;
    const float *W2 = ptr; ptr += H * C;
    const float *b2 = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16], hidden[16], logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // dequantize and compute features
        float sum = 0.0f, sum2 = 0.0f, sum3 = 0.0f, sum4 = 0.0f;
        float xmin = 1e9f, xmax = -1e9f;
        float x_arr[64];
        for (int j = 0; j < 64; j++) {
            float v = xi[j] * (8.0f / 255.0f) - 4.0f;
            x_arr[j] = v;
            sum += v;
            xmin = fminf(xmin, v);
            xmax = fmaxf(xmax, v);
        }
        float mean = sum / 64.0f;
        for (int j = 0; j < 64; j++) {
            float c = x_arr[j] - mean;
            float c2 = c * c;
            sum2 += c2;
            sum3 += c2 * c;
            sum4 += c2 * c2;
        }
        float var = sum2 / 64.0f;
        float std = var > 0.0f ? sqrtf(var) : 1.0f;

        // diff1 (63)
        float diff1[63], diff1_sum = 0.0f, diff1_abs_sum = 0.0f, diff1_abs_max = 0.0f;
        for (int j = 0; j < 63; j++) {
            float d = x_arr[j+1] - x_arr[j];
            diff1[j] = d;
            diff1_sum += d;
            float ad = fabsf(d);
            diff1_abs_sum += ad;
            diff1_abs_max = fmaxf(diff1_abs_max, ad);
        }
        float diff1_mean = diff1_sum / 63.0f;
        float diff1_var = 0.0f;
        for (int j = 0; j < 63; j++) {
            float d = diff1[j] - diff1_mean;
            diff1_var += d * d;
        }
        diff1_var /= 63.0f;
        float diff1_std = sqrtf(diff1_var);

        // diff2 (62)
        float diff2_abs_sum = 0.0f;
        for (int j = 0; j < 62; j++) {
            float d = x_arr[j+2] - 2.0f * x_arr[j+1] + x_arr[j];
            diff2_abs_sum += fabsf(d);
        }

        // autocorr lag 1, 2
        float ac1 = 0.0f, ac2 = 0.0f;
        if (var > 0.0f) {
            for (int j = 0; j < 63; j++) ac1 += (x_arr[j] - mean) * (x_arr[j+1] - mean);
            ac1 /= (63.0f * var);
            for (int j = 0; j < 62; j++) ac2 += (x_arr[j] - mean) * (x_arr[j+2] - mean);
            ac2 /= (62.0f * var);
        }

        // zero crossings
        int zc = 0;
        for (int j = 0; j < 63; j++) {
            if ((x_arr[j] - mean) * (x_arr[j+1] - mean) < 0.0f) zc++;
        }
        float zcr = zc / 63.0f;

        // energy and peak-to-RMS
        float energy = 0.0f, peak = 0.0f;
        for (int j = 0; j < 64; j++) {
            energy += x_arr[j] * x_arr[j];
            peak = fmaxf(peak, fabsf(x_arr[j]));
        }
        energy /= 64.0f;
        float rms = energy > 0.0f ? sqrtf(energy) : 1.0f;
        float peak_to_rms = peak / rms;

        // pack raw features
        float raw[16] = {
            mean, var,
            var > 0.0f ? sum3 / 64.0f / (std*std*std) : 0.0f,
            var > 0.0f ? sum4 / 64.0f / (var*var) - 3.0f : 0.0f,
            xmin, xmax, xmax - xmin,
            diff1_abs_sum / 63.0f,
            diff1_std,
            diff1_abs_max,
            ac1, ac2,
            zcr,
            diff2_abs_sum / 62.0f,
            energy,
            peak_to_rms
        };

        // normalize
        for (int f = 0; f < 16; f++) feat[f] = (raw[f] - f_mean[f]) / f_std[f];

        // hidden layer
        for (int h = 0; h < H; h++) {
            float acc = b1[h];
            for (int f = 0; f < 16; f++) acc += feat[f] * W1[f * H + h];
            hidden[h] = acc > 0.0f ? acc : 0.0f;
        }

        // output layer
        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            for (int h = 0; h < H; h++) acc += hidden[h] * W2[h * C + c];
            logits[c] = acc;
        }

        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```