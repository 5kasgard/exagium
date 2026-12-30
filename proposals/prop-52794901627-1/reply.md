```hypothesis
Family: anomfeat-mlp (engineered temporal/spectral features + tiny MLP). The 64-sample windows are quantized noisy sinusoids; anomalies are spikes, level shifts, or frequency changes. Hand-crafted features (moments, differences, autocorrelations, Goertzel magnitudes at key bins, spectral centroid) directly target these distortions and are far fewer than per-position lookup tables. A 20→16→2 MLP on normalized features should exceed label-linear (0.9695) and approach the best feature-based results (0.9815) at ~2k instructions/item. Failure mode: if feature statistics drift between train/dev or Goertzel implementation mismatches, accuracy collapses.
```
```python
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
N_FEAT, N_HID, N_CLS = 20, 16, 2
MAGIC = 0x414E4F4D  # 'ANOM'
DEQ_SCALE = 8.0 / 255.0
DEQ_OFFSET = -4.0
GOERTZEL_BINS = (1, 2, 4, 8, 16)
AUTOCORR_LAGS = (1, 2, 4, 8)
CENTROID_MAX_BIN = 8


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(q):  # q: (64,) uint8 -> (20,) float32
    x = q.astype(np.float32) * DEQ_SCALE + DEQ_OFFSET
    N = 64
    feats = []

    # 1. Basic stats (4)
    feats.append(x.mean())
    feats.append(x.std())
    feats.append(x.min())
    feats.append(x.max())

    # 2. First differences (3)
    d1 = x[1:] - x[:-1]
    feats.append(d1.mean())
    feats.append(d1.std())
    feats.append(np.abs(d1).max())

    # 3. Second differences (2)
    d2 = d1[1:] - d1[:-1]
    feats.append(d2.mean())
    feats.append(d2.std())

    # 4. Autocorrelations at lags 1,2,4,8 (4)
    for lag in AUTOCORR_LAGS:
        if lag < N:
            x1, x2 = x[:-lag], x[lag:]
            m1, m2 = x1.mean(), x2.mean()
            s1, s2 = x1.std(), x2.std()
            if s1 > 1e-8 and s2 > 1e-8:
                corr = ((x1 - m1) * (x2 - m2)).mean() / (s1 * s2)
            else:
                corr = 0.0
            feats.append(corr)
        else:
            feats.append(0.0)

    # 5. Zero crossing rate on mean-centered (1)
    xc = x - x.mean()
    zc = ((xc[:-1] * xc[1:]) < 0).sum() / (N - 1)
    feats.append(zc)

    # 6. Goertzel magnitudes at bins 1,2,4,8,16 (5)
    for k in GOERTZEL_BINS:
        omega = 2 * np.pi * k / N
        coeff = 2 * np.cos(omega)
        s1 = s2 = 0.0
        for n in range(N):
            s0 = x[n] + coeff * s1 - s2
            s2 = s1
            s1 = s0
        real = s1 - s2 * np.cos(omega)
        imag = s2 * np.sin(omega)
        feats.append(np.sqrt(real * real + imag * imag))

    # 7. Spectral centroid over bins 1..8 (1)
    mags = []
    for k in range(1, CENTROID_MAX_BIN + 1):
        omega = 2 * np.pi * k / N
        coeff = 2 * np.cos(omega)
        s1 = s2 = 0.0
        for n in range(N):
            s0 = x[n] + coeff * s1 - s2
            s2 = s1
            s1 = s0
        real = s1 - s2 * np.cos(omega)
        imag = s2 * np.sin(omega)
        mags.append(np.sqrt(real * real + imag * imag))
    mags = np.array(mags, np.float32)
    freqs = np.arange(1, CENTROID_MAX_BIN + 1, dtype=np.float32)
    centroid = np.sum(freqs * mags) / mags.sum() if mags.sum() > 1e-8 else 0.0
    feats.append(centroid)

    return np.array(feats, dtype=np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Extract features for all training windows
    feats = np.zeros((n, N_FEAT), dtype=np.float32)
    for i in range(n):
        feats[i] = extract_features(X_bytes[i])

    # Normalize features
    f_mean = feats.mean(axis=0)
    f_std = feats.std(axis=0)
    f_std = np.maximum(f_std, 1e-8)
    feats_norm = (feats - f_mean) / f_std

    # MLP init
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (N_FEAT, N_HID)) * math.sqrt(6.0 / N_FEAT)).astype(np.float32)
    b1 = np.zeros(N_HID, np.float32)
    W2 = (rng.uniform(-1, 1, (N_HID, N_CLS)) * math.sqrt(6.0 / N_HID)).astype(np.float32)
    b2 = np.zeros(N_CLS, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = feats_norm[idx], y[idx]
            h = z @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2
            g = softmax_grad(logits, yy)
            gh = (g @ W2.T) * (h > 0)
            grads = [
                z.T @ gh + L2 * W1,
                gh.sum(0),
                h_relu.T @ g + L2 * W2,
                g.sum(0),
            ]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, n_feat, n_hid, n_cls, f_mean, f_std, W1, b1, W2, b2
    out = struct.pack("<4i", MAGIC, N_FEAT, N_HID, N_CLS)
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

static float goertzel_mag(const float *x, int N, int k) {
    float omega = 2.0f * M_PI * k / N;
    float coeff = 2.0f * cosf(omega);
    float s1 = 0.0f, s2 = 0.0f;
    for (int n = 0; n < N; n++) {
        float s0 = x[n] + coeff * s1 - s2;
        s2 = s1; s1 = s0;
    }
    float real = s1 - s2 * cosf(omega);
    float imag = s2 * sinf(omega);
    return sqrtf(real*real + imag*imag);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x414E4F4D) { fprintf(stderr, "bad magic\n"); return 3; }
    int n_feat = hd[1], n_hid = hd[2], n_cls = hd[3];
    if (n_feat != 20 || n_hid != 16 || n_cls != 2) { fprintf(stderr, "bad dims\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *f_mean = p; p += n_feat;
    const float *f_std  = p; p += n_feat;
    const float *W1 = p; p += (long)n_feat * n_hid;
    const float *b1 = p; p += n_hid;
    const float *W2 = p; p += (long)n_hid * n_cls;
    const float *b2 = p; p += n_cls;

    long expected = 16 + 4L * (n_feat*2 + (long)n_feat*n_hid + n_hid + (long)n_hid*n_cls + n_cls);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[20], feat_n[20], hid[16], logits[2];
    const int D = 64;
    const int autocorr_lags[4] = {1,2,4,8};
    const int goertzel_bins[5] = {1,2,4,8,16};

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }

        // Dequantize
        float xf[64];
        for (int j = 0; j < D; j++) xf[j] = xi[j] * (8.0f/255.0f) - 4.0f;

        // 1. Basic stats (4)
        float sum = 0, sum2 = 0, xmin = xf[0], xmax = xf[0];
        for (int j = 0; j < D; j++) { sum += xf[j]; sum2 += xf[j]*xf[j]; if (xf[j] < xmin) xmin = xf[j]; if (xf[j] > xmax) xmax = xf[j]; }
        float mean = sum / D;
        float std = sqrtf(fmaxf(sum2/D - mean*mean, 0));
        feat[0] = mean; feat[1] = std; feat[2] = xmin; feat[3] = xmax;

        // 2. First differences (3)
        float d1_sum = 0, d1_sum2 = 0, d1_maxabs = 0;
        float d1[63];
        for (int j = 0; j < D-1; j++) { d1[j] = xf[j+1] - xf[j]; d1_sum += d1[j]; d1_sum2 += d1[j]*d1[j]; float a = fabsf(d1[j]); if (a > d1_maxabs) d1_maxabs = a; }
        feat[4] = d1_sum / (D-1);
        feat[5] = sqrtf(fmaxf(d1_sum2/(D-1) - feat[4]*feat[4], 0));
        feat[6] = d1_maxabs;

        // 3. Second differences (2)
        float d2_sum = 0, d2_sum2 = 0;
        for (int j = 0; j < D-2; j++) { float d = d1[j+1] - d1[j]; d2_sum += d; d2_sum2 += d*d; }
        feat[7] = d2_sum / (D-2);
        feat[8] = sqrtf(fmaxf(d2_sum2/(D-2) - feat[7]*feat[7], 0));

        // 4. Autocorrelations (4)
        for (int li = 0; li < 4; li++) {
            int lag = autocorr_lags[li];
            if (lag < D) {
                float s1=0, s2=0, s12=0, s11=0, s22=0;
                int m = D - lag;
                for (int j = 0; j < m; j++) { float a=xf[j], b=xf[j+lag]; s1+=a; s2+=b; s12+=a*b; s11+=a*a; s22+=b*b; }
                float m1 = s1/m, m2 = s2/m;
                float v1 = s11/m - m1*m1, v2 = s22/m - m2*m2;
                if (v1 > 1e-8f && v2 > 1e-8f) feat[9+li] = (s12/m - m1*m2) / sqrtf(v1*v2);
                else feat[9+li] = 0.0f;
            } else feat[9+li] = 0.0f;
        }

        // 5. Zero crossing rate (1)
        int zc = 0;
        for (int j = 0; j < D-1; j++) { float a = xf[j]-mean, b = xf[j+1]-mean; if (a*b < 0) zc++; }
        feat[13] = (float)zc / (D-1);

        // 6. Goertzel magnitudes (5)
        for (int bi = 0; bi < 5; bi++) feat[14+bi] = goertzel_mag(xf, D, goertzel_bins[bi]);

        // 7. Spectral centroid over bins 1..8 (1)
        float mags[8], freq_sum = 0, mag_sum = 0;
        for (int k = 1; k <= 8; k++) {
            float m = goertzel_mag(xf, D, k);
            mags[k-1] = m;
            freq_sum += k * m;
            mag_sum += m;
        }
        feat[19] = (mag_sum > 1e-8f) ? freq_sum / mag_sum : 0.0f;

        // Normalize features
        for (int j = 0; j < n_feat; j++) feat_n[j] = (feat[j] - f_mean[j]) / f_std[j];

        // MLP forward: 20 -> 16 (ReLU) -> 2
        for (int h = 0; h < n_hid; h++) {
            float v = b1[h];
            for (int j = 0; j < n_feat; j++) v += feat_n[j] * W1[(long)j * n_hid + h];
            hid[h] = v > 0 ? v : 0;
        }
        for (int c = 0; c < n_cls; c++) {
            float v = b2[c];
            for (int h = 0; h < n_hid; h++) v += hid[h] * W2[(long)h * n_cls + c];
            logits[c] = v;
        }
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```