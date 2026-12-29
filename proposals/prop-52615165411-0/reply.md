```hypothesis
Family: specmlp (spectral-feature MLP). Extracts 10 statistical/spectral features from the 64-sample window (mean, std, max abs deviation, max 1st/2nd diff, spectral centroid, bandwidth, flatness, high-frequency ratio, dominant frequency) and classifies with a 16-unit ReLU MLP. This directly targets the three anomaly types (spike, level shift, frequency change) with features that are far more informative than raw bytes, while keeping inference cost very low (≈5k instructions). If dev accuracy does not exceed label-linear (≈0.96) or cost exceeds 10k instructions, the approach fails.
```

```python
import json, math, struct, sys

import numpy as np

# hyperparameters
H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x414E4F4D  # 'ANOM'
F = 10  # number of features
EPS = 1e-12

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X_float):
    """X_float: (n, 64) float32, returns (n, F) float32"""
    n = X_float.shape[0]
    feats = np.zeros((n, F), dtype=np.float32)
    # 1: mean, 2: std, 3: max abs deviation from mean
    mean = X_float.mean(axis=1)
    std = X_float.std(axis=1)
    feats[:, 0] = mean
    feats[:, 1] = std
    feats[:, 2] = np.max(np.abs(X_float - mean[:, None]), axis=1)
    # 4: max abs first difference, 5: max abs second difference
    diff1 = np.diff(X_float, axis=1)
    feats[:, 3] = np.max(np.abs(diff1), axis=1)
    diff2 = np.diff(diff1, axis=1)
    feats[:, 4] = np.max(np.abs(diff2), axis=1)
    # spectral features (6-10)
    # FFT on each row
    X_fft = np.fft.rfft(X_float, axis=1)  # (n, 33) complex
    power = np.abs(X_fft) ** 2            # (n, 33)
    freqs = np.arange(33, dtype=np.float32)
    total_power = power.sum(axis=1)
    # avoid division by zero
    mask = total_power > 0
    # centroid
    centroid = np.zeros(n, dtype=np.float32)
    centroid[mask] = np.sum(freqs * power, axis=1)[mask] / total_power[mask]
    # bandwidth
    bandwidth = np.zeros(n, dtype=np.float32)
    bandwidth[mask] = np.sqrt(np.sum((freqs - centroid[:, None]) ** 2 * power, axis=1)[mask] / total_power[mask])
    # flatness
    log_power = np.log(power + EPS)
    geo_mean = np.exp(np.mean(log_power, axis=1))
    arith_mean = total_power / 33.0
    flatness = geo_mean / arith_mean
    # high-frequency ratio (bins 10-32)
    high_power = power[:, 10:].sum(axis=1)
    high_ratio = np.zeros(n, dtype=np.float32)
    high_ratio[mask] = high_power[mask] / total_power[mask]
    # dominant frequency index
    dominant = np.argmax(power, axis=1).astype(np.float32)
    feats[:, 5] = centroid
    feats[:, 6] = bandwidth
    feats[:, 7] = flatness
    feats[:, 8] = high_ratio
    feats[:, 9] = dominant
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    # read data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]
    # convert to float
    X_float = (X_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0
    # compute features
    feats = compute_features(X_float)
    # normalize features
    feat_mean = feats.mean(axis=0)
    feat_std = feats.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    feats_norm = (feats - feat_mean) / feat_std
    # train MLP
    rng = np.random.default_rng(SEED)
    k = F
    if H:
        W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [W1, b1, W2, b2]
    else:
        W1 = np.zeros((k, C), np.float32)
        b1 = np.zeros(C, np.float32)
        params = [W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = feats_norm[idx], y[idx]
            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)
            if H:
                a = z @ W1 + b1
                h = np.maximum(a, 0)
                g = sg(h @ W2 + b2)
                gh = (g @ W2.T) * (a > 0)
                grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            else:
                g = sg(z @ W1 + b1)
                grads = [z.T @ g + L2 * W1, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    # write weights.bin
    # header: magic, F, H, C
    out = struct.pack("<4i", MAGIC, F, H, C)
    # feature mean and std
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    # W1, b1
    out += params[0].astype("<f4").tobytes()
    out += params[1].astype("<f4").tobytes()
    if H:
        out += params[2].astype("<f4").tobytes()
        out += params[3].astype("<f4").tobytes()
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

#define MAGIC 0x414E4F4D
#define F 10
#define H 16
#define C 2
#define N_SAMPLES 64
#define FFT_SIZE 64
#define EPS 1e-12f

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

/* iterative radix-2 FFT for real input of size 64 */
static void fft_real(const float *in, float *real, float *imag) {
    int n = FFT_SIZE;
    // copy input to real, zero imag
    for (int i = 0; i < n; i++) {
        real[i] = in[i];
        imag[i] = 0.0f;
    }
    // bit-reversal permutation
    for (int i = 1, j = 0; i < n; i++) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            float tmp = real[i]; real[i] = real[j]; real[j] = tmp;
            tmp = imag[i]; imag[i] = imag[j]; imag[j] = tmp;
        }
    }
    // Cooley-Tukey
    for (int len = 2; len <= n; len <<= 1) {
        float ang = -2.0f * M_PI / len;
        float wlen_real = cosf(ang);
        float wlen_imag = sinf(ang);
        for (int i = 0; i < n; i += len) {
            float w_real = 1.0f, w_imag = 0.0f;
            for (int j = 0; j < len/2; j++) {
                int u = i + j;
                int v = i + j + len/2;
                float u_real = real[u], u_imag = imag[u];
                float v_real = real[v] * w_real - imag[v] * w_imag;
                float v_imag = real[v] * w_imag + imag[v] * w_real;
                real[u] = u_real + v_real;
                imag[u] = u_imag + v_imag;
                real[v] = u_real - v_real;
                imag[v] = u_imag - v_imag;
                // update w
                float nw_real = w_real * wlen_real - w_imag * wlen_imag;
                float nw_imag = w_real * wlen_imag + w_imag * wlen_real;
                w_real = nw_real; w_imag = nw_imag;
            }
        }
    }
}

static void compute_features(const float *x, float *feat, const float *feat_mean, const float *feat_std) {
    // x: 64 floats
    float mean = 0.0f;
    for (int i = 0; i < N_SAMPLES; i++) mean += x[i];
    mean /= N_SAMPLES;

    float std = 0.0f, max_abs_dev = 0.0f;
    for (int i = 0; i < N_SAMPLES; i++) {
        float d = x[i] - mean;
        std += d * d;
        float ad = fabsf(d);
        if (ad > max_abs_dev) max_abs_dev = ad;
    }
    std = sqrtf(std / N_SAMPLES);

    // first and second differences
    float max_abs_diff1 = 0.0f, max_abs_diff2 = 0.0f;
    float diff1[N_SAMPLES-1];
    for (int i = 0; i < N_SAMPLES-1; i++) {
        diff1[i] = x[i+1] - x[i];
        float ad = fabsf(diff1[i]);
        if (ad > max_abs_diff1) max_abs_diff1 = ad;
    }
    for (int i = 0; i < N_SAMPLES-2; i++) {
        float d2 = diff1[i+1] - diff1[i];
        float ad = fabsf(d2);
        if (ad > max_abs_diff2) max_abs_diff2 = ad;
    }

    // FFT
    float real[FFT_SIZE], imag[FFT_SIZE];
    fft_real(x, real, imag);
    // power spectrum (first 33 bins)
    float power[33];
    float total_power = 0.0f;
    for (int k = 0; k < 33; k++) {
        power[k] = real[k]*real[k] + imag[k]*imag[k];
        total_power += power[k];
    }

    float centroid = 0.0f, bandwidth = 0.0f, flatness = 0.0f, high_ratio = 0.0f;
    int dominant = 0;
    float max_power = -1.0f;

    if (total_power > 0.0f) {
        // centroid
        for (int k = 0; k < 33; k++) centroid += k * power[k];
        centroid /= total_power;
        // bandwidth
        for (int k = 0; k < 33; k++) {
            float d = k - centroid;
            bandwidth += d * d * power[k];
        }
        bandwidth = sqrtf(bandwidth / total_power);
        // flatness
        float log_sum = 0.0f;
        for (int k = 0; k < 33; k++) log_sum += logf(power[k] + EPS);
        float geo_mean = expf(log_sum / 33.0f);
        float arith_mean = total_power / 33.0f;
        flatness = geo_mean / arith_mean;
        // high-frequency ratio (bins 10-32)
        float high_power = 0.0f;
        for (int k = 10; k < 33; k++) high_power += power[k];
        high_ratio = high_power / total_power;
        // dominant frequency
        for (int k = 0; k < 33; k++) {
            if (power[k] > max_power) {
                max_power = power[k];
                dominant = k;
            }
        }
    }

    // raw features
    float raw[F] = {mean, std, max_abs_dev, max_abs_diff1, max_abs_diff2,
                    centroid, bandwidth, flatness, high_ratio, (float)dominant};
    // normalize
    for (int i = 0; i < F; i++) {
        feat[i] = (raw[i] - feat_mean[i]) / feat_std[i];
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 16 || hd[0] != MAGIC) { fprintf(stderr, "bad weights\n"); return 3; }
    int f = hd[1], h = hd[2], c = hd[3];
    if (f != F || h != H || c != C) { fprintf(stderr, "bad weights dims\n"); return 3; }
    // expected size: header(16) + feat_mean[F] + feat_std[F] + W1[F*H] + b1[H] + W2[H*C] + b2[C]
    long expected = 16 + 4L * (2*F + F*H + H + H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *feat_mean = (const float *)(hd + 4);
    const float *feat_std = feat_mean + F;
    const float *W1 = feat_std + F;
    const float *b1 = W1 + F*H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + H*C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(F * sizeof(float));
    float *hidden = malloc(H * sizeof(float));
    float *scores = malloc(C * sizeof(float));
    float fft_real_arr[FFT_SIZE], fft_imag_arr[FFT_SIZE];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != N_SAMPLES) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, N_SAMPLES); return 3; }
        // convert bytes to float
        float xf[N_SAMPLES];
        for (int j = 0; j < N_SAMPLES; j++) {
            xf[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;
        }
        // compute features
        compute_features(xf, feat, feat_mean, feat_std);
        // forward pass: hidden = ReLU(feat @ W1 + b1)
        for (int u = 0; u < H; u++) {
            float sum = b1[u];
            for (int j = 0; j < F; j++) sum += feat[j] * W1[j*H + u];
            hidden[u] = sum > 0.0f ? sum : 0.0f;
        }
        // output = hidden @ W2 + b2
        for (int cl = 0; cl < C; cl++) {
            float sum = b2[cl];
            for (int u = 0; u < H; u++) sum += hidden[u] * W2[u*C + cl];
            scores[cl] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int cl = 1; cl < C; cl++) if (scores[cl] > scores[best]) best = (unsigned char)cl;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```