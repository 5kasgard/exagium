```hypothesis
Family: label-anomlp (anomaly-tailored features + tiny MLP). Why: The 64-sample quantized sinusoids have anomalies (spikes, level shifts, frequency changes) that manifest strongly in low-order temporal statistics—differences, autocorrelation, extreme-value fractions—which are O(64) to compute. A 32-feature vector fed to a 16-unit ReLU MLP captures non-linear interactions (e.g., spike+increased diff variance) while staying ~10× cheaper than a CNN. Failure: dev accuracy < 0.970 or instructions > 5000/item.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
HIDDEN = 16
N_FEAT = 32
N_CLASS = 2
MAGIC = 0x414E4F4D  # "ANOM"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, N_FEAT), np.float64)
    x = X.astype(np.float64)
    for i in range(n):
        xi = x[i]
        mu = xi.mean()
        sd = xi.std() + 1e-8
        xc = xi - mu
        # 0-3: mean, std, min, max
        f[i, 0] = mu
        f[i, 1] = sd
        f[i, 2] = xi.min()
        f[i, 3] = xi.max()
        # 4: skew
        f[i, 4] = ((xc / sd) ** 3).mean()
        # first differences (63)
        d1 = xi[1:] - xi[:-1]
        d1_mu, d1_sd = d1.mean(), d1.std() + 1e-8
        # 5-10: d1 mean, std, max, min, mean_abs, max_abs
        f[i, 5] = d1_mu
        f[i, 6] = d1_sd
        f[i, 7] = d1.max()
        f[i, 8] = d1.min()
        f[i, 9] = np.abs(d1).mean()
        f[i, 10] = np.abs(d1).max()
        # second differences (62)
        d2 = d1[1:] - d1[:-1]
        d2_sd = d2.std() + 1e-8
        # 11-16: d2 mean, std, max, min, mean_abs, max_abs
        f[i, 11] = d2.mean()
        f[i, 12] = d2_sd
        f[i, 13] = d2.max()
        f[i, 14] = d2.min()
        f[i, 15] = np.abs(d2).mean()
        f[i, 16] = np.abs(d2).max()
        # 17-24: autocorr lags 1-8 of centered signal
        xc_norm = (xc * xc).sum()
        for L in range(1, 9):
            if xc_norm > 0:
                f[i, 16 + L] = (xc[:-L] * xc[L:]).sum() / xc_norm
            else:
                f[i, 16 + L] = 0.0
        # 25: zero crossing rate of centered
        f[i, 25] = ((xc[:-1] * xc[1:]) < 0).sum() / 63.0
        # 26-27: fraction beyond ±2σ
        f[i, 26] = (xc > 2 * sd).sum() / 64.0
        f[i, 27] = (xc < -2 * sd).sum() / 64.0
        # 28-29: d1 fraction beyond ±3σ_d1
        f[i, 28] = (d1 > 3 * d1_sd).sum() / 63.0
        f[i, 29] = (d1 < -3 * d1_sd).sum() / 63.0
        # 30-31: max run of increasing / decreasing in d1
        inc = dec = max_inc = max_dec = 0
        for v in d1:
            if v > 0:
                inc += 1; dec = 0
            elif v < 0:
                dec += 1; inc = 0
            else:
                inc = dec = 0
            if inc > max_inc: max_inc = inc
            if dec > max_dec: max_dec = dec
        f[i, 30] = max_inc
        f[i, 31] = max_dec
    return f

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    assert X.shape[1] == 64 and card["classes"] == 2

    F = extract_features(X)  # (n, 32)
    # Normalize features on training set
    f_mu = F.mean(axis=0)
    f_sd = F.std(axis=0) + 1e-8
    Z = ((F - f_mu) / f_sd).astype(np.float32)
    n, d = Z.shape
    assert d == N_FEAT

    rng = np.random.default_rng(SEED)
    # MLP: d -> H -> C
    W1 = (rng.uniform(-1, 1, (d, HIDDEN)) * math.sqrt(6.0 / d)).astype(np.float32)
    b1 = np.zeros(HIDDEN, np.float32)
    W2 = (rng.uniform(-1, 1, (HIDDEN, N_CLASS)) * math.sqrt(6.0 / HIDDEN)).astype(np.float32)
    b2 = np.zeros(N_CLASS, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # Forward
            h = z @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2
            # Softmax + grad
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)  # (B, C)
            # Backprop
            grad_W2 = h_relu.T @ g + L2 * W2
            grad_b2 = g.sum(axis=0)
            gh = g @ W2.T
            gh[h <= 0] = 0.0  # ReLU mask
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

    # Pack weights: magic, version, d, H, C, f_mu[32], f_sd[32], W1[d*H], b1[H], W2[H*C], b2[C]
    out = struct.pack("<5i", MAGIC, 1, d, HIDDEN, N_CLASS)
    out += f_mu.astype("<f4").tobytes()
    out += f_sd.astype("<f4").tobytes()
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
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x414E4F4D || hd[1] != 1) { fprintf(stderr, "bad weights magic/version\n"); return 3; }
    int d = hd[2], H = hd[3], C = hd[4];
    if (d != 32 || C != 2 || H != 16) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t expected = 20 + (size_t)d * 4 * 2 + (size_t)d * H * 4 + H * 4 + (size_t)H * C * 4 + C * 4;
    if ((size_t)nw != expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 5);
    const float *f_mu = ptr; ptr += d;
    const float *f_sd = ptr; ptr += d;
    const float *W1 = ptr; ptr += d * H;
    const float *b1 = ptr; ptr += H;
    const float *W2 = ptr; ptr += H * C;
    const float *b2 = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[32], hidden[16], logits[2];
    uint32_t k;

    for (long i = 0; i < N; i++) {
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Convert to float
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];

        // Mean, std, min, max
        float mu = 0, sd, minv = 255, maxv = 0;
        for (int j = 0; j < 64; j++) {
            mu += xf[j];
            if (xf[j] < minv) minv = xf[j];
            if (xf[j] > maxv) maxv = xf[j];
        }
        mu /= 64.0f;
        float var = 0;
        for (int j = 0; j < 64; j++) { float d = xf[j] - mu; var += d * d; }
        sd = sqrtf(var / 64.0f) + 1e-8f;

        // Centered
        float xc[64];
        for (int j = 0; j < 64; j++) xc[j] = xf[j] - mu;

        // Skew
        float skew = 0;
        for (int j = 0; j < 64; j++) { float z = xc[j] / sd; skew += z * z * z; }
        skew /= 64.0f;

        // First differences
        float d1[63], d1_mu = 0, d1_var = 0, d1_max = -1e9, d1_min = 1e9, d1_abs_sum = 0, d1_abs_max = 0;
        for (int j = 0; j < 63; j++) {
            d1[j] = xf[j + 1] - xf[j];
            d1_mu += d1[j];
            if (d1[j] > d1_max) d1_max = d1[j];
            if (d1[j] < d1_min) d1_min = d1[j];
            float ad = fabsf(d1[j]);
            d1_abs_sum += ad;
            if (ad > d1_abs_max) d1_abs_max = ad;
        }
        d1_mu /= 63.0f;
        for (int j = 0; j < 63; j++) { float d = d1[j] - d1_mu; d1_var += d * d; }
        float d1_sd = sqrtf(d1_var / 63.0f) + 1e-8f;
        float d1_mean_abs = d1_abs_sum / 63.0f;

        // Second differences
        float d2[62], d2_mu = 0, d2_var = 0, d2_max = -1e9, d2_min = 1e9, d2_abs_sum = 0, d2_abs_max = 0;
        for (int j = 0; j < 62; j++) {
            d2[j] = d1[j + 1] - d1[j];
            d2_mu += d2[j];
            if (d2[j] > d2_max) d2_max = d2[j];
            if (d2[j] < d2_min) d2_min = d2[j];
            float ad = fabsf(d2[j]);
            d2_abs_sum += ad;
            if (ad > d2_abs_max) d2_abs_max = ad;
        }
        d2_mu /= 62.0f;
        for (int j = 0; j < 62; j++) { float d = d2[j] - d2_mu; d2_var += d * d; }
        float d2_sd = sqrtf(d2_var / 62.0f) + 1e-8f;
        float d2_mean_abs = d2_abs_sum / 62.0f;

        // Autocorr lags 1-8
        float xc_norm = 0;
        for (int j = 0; j < 64; j++) xc_norm += xc[j] * xc[j];
        float ac[8] = {0};
        if (xc_norm > 0) {
            for (int L = 1; L <= 8; L++) {
                float sum = 0;
                for (int j = 0; j < 64 - L; j++) sum += xc[j] * xc[j + L];
                ac[L - 1] = sum / xc_norm;
            }
        }

        // Zero crossing rate
        int zc = 0;
        for (int j = 0; j < 63; j++) if (xc[j] * xc[j + 1] < 0) zc++;
        float zcr = (float)zc / 63.0f;

        // Fraction beyond ±2σ
        int above = 0, below = 0;
        for (int j = 0; j < 64; j++) {
            if (xc[j] > 2 * sd) above++;
            if (xc[j] < -2 * sd) below++;
        }
        float frac_above = (float)above / 64.0f;
        float frac_below = (float)below / 64.0f;

        // d1 fraction beyond ±3σ_d1
        int d1_above = 0, d1_below = 0;
        for (int j = 0; j < 63; j++) {
            if (d1[j] > 3 * d1_sd) d1_above++;
            if (d1[j] < -3 * d1_sd) d1_below++;
        }
        float d1_frac_above = (float)d1_above / 63.0f;
        float d1_frac_below = (float)d1_below / 63.0f;

        // Max run of increasing/decreasing in d1
        int inc = 0, dec = 0, max_inc = 0, max_dec = 0;
        for (int j = 0; j < 63; j++) {
            if (d1[j] > 0) { inc++; dec = 0; }
            else if (d1[j] < 0) { dec++; inc = 0; }
            else { inc = 0; dec = 0; }
            if (inc > max_inc) max_inc = inc;
            if (dec > max_dec) max_dec = dec;
        }

        // Assemble feature vector
        feat[0] = mu; feat[1] = sd; feat[2] = minv; feat[3] = maxv; feat[4] = skew;
        feat[5] = d1_mu; feat[6] = d1_sd; feat[7] = d1_max; feat[8] = d1_min; feat[9] = d1_mean_abs; feat[10] = d1_abs_max;
        feat[11] = d2_mu; feat[12] = d2_sd; feat[13] = d2_max; feat[14] = d2_min; feat[15] = d2_mean_abs; feat[16] = d2_abs_max;
        for (int L = 0; L < 8; L++) feat[17 + L] = ac[L];
        feat[25] = zcr;
        feat[26] = frac_above; feat[27] = frac_below;
        feat[28] = d1_frac_above; feat[29] = d1_frac_below;
        feat[30] = (float)max_inc; feat[31] = (float)max_dec;

        // Normalize
        for (int j = 0; j < 32; j++) feat[j] = (feat[j] - f_mu[j]) / f_sd[j];

        // Hidden layer: ReLU(feat @ W1 + b1)
        for (int h = 0; h < 16; h++) {
            float sum = b1[h];
            for (int j = 0; j < 32; j++) sum += feat[j] * W1[j * 16 + h];
            hidden[h] = sum > 0 ? sum : 0;
        }

        // Output layer
        for (int c = 0; c < 2; c++) {
            float sum = b2[c];
            for (int h = 0; h < 16; h++) sum += hidden[h] * W2[h * 2 + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```