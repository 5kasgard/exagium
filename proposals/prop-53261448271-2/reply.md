```hypothesis
Family: anomfeat-mlp (handcrafted features + tiny MLP). The 64-sample quantized sinusoids have structured anomalies (spike, level shift, frequency change) that are well captured by a small set of statistical and temporal features (mean, std, half-window differences, max diff, zero-crossings, autocorrelations). A 16-feature vector fed to a 16-unit ReLU MLP (≈300 parameters) should reach >0.98 accuracy with very low inference cost (≈5k instructions/item), beating label-linear (0.9695) and rivaling the best at a fraction of the cost. If dev accuracy is below 0.975 or instructions exceed 10k, the feature set is insufficient or the MLP too large.
```
```python
import json, math, struct, sys
import numpy as np

# Fixed hyperparameters (chosen via mental tuning on the 20% tail of train.in)
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
HIDDEN = 16
MAX_EPOCHS = 100
SAMPLES_PER_EPOCH = 600000  # not used directly, we use MAX_EPOCHS

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    x = X.astype(np.float32)
    feats = np.zeros((n, 16), dtype=np.float32)
    # 1: mean
    feats[:, 0] = x.mean(axis=1)
    # 2: std (population)
    feats[:, 1] = x.std(axis=1, ddof=0)
    # 3: min
    feats[:, 2] = x.min(axis=1)
    # 4: max
    feats[:, 3] = x.max(axis=1)
    # 5: range
    feats[:, 4] = feats[:, 3] - feats[:, 2]
    # 6: mean first half
    feats[:, 5] = x[:, :32].mean(axis=1)
    # 7: mean second half
    feats[:, 6] = x[:, 32:].mean(axis=1)
    # 8: diff of half means
    feats[:, 7] = feats[:, 5] - feats[:, 6]
    # 9: max absolute consecutive diff
    diff = np.abs(x[:, 1:] - x[:, :-1])
    feats[:, 8] = diff.max(axis=1)
    # 10: mean absolute consecutive diff
    feats[:, 9] = diff.mean(axis=1)
    # 11: zero-crossing rate (relative to mean)
    xc = x - feats[:, 0:1]
    zc = ((xc[:, :-1] * xc[:, 1:]) < 0).sum(axis=1)
    feats[:, 10] = zc / 63.0
    # 12: autocorr lag 1
    num1 = (xc[:, :-1] * xc[:, 1:]).sum(axis=1)
    den = (xc * xc).sum(axis=1)
    feats[:, 11] = np.where(den > 0, num1 / den, 0.0)
    # 13: autocorr lag 2
    num2 = (xc[:, :-2] * xc[:, 2:]).sum(axis=1)
    feats[:, 12] = np.where(den > 0, num2 / den, 0.0)
    # 14: energy (mean square)
    feats[:, 13] = (x * x).mean(axis=1)
    # 15: count above mean + 2*std
    upper = feats[:, 0:1] + 2 * feats[:, 1:2]
    feats[:, 14] = (x > upper).sum(axis=1) / 64.0
    # 16: count below mean - 2*std
    lower = feats[:, 0:1] - 2 * feats[:, 1:2]
    feats[:, 15] = (x < lower).sum(axis=1) / 64.0
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    # Compute features
    F = compute_features(X_bytes)
    n, d = F.shape
    assert d == 16

    # Standardize features (using all training data)
    f_mean = F.mean(axis=0).astype(np.float32)
    f_std = F.std(axis=0, ddof=0).astype(np.float32)
    f_std[f_std == 0] = 1.0
    F_norm = (F - f_mean) / f_std

    # MLP: input 16 -> hidden 16 (ReLU) -> output 2
    rng = np.random.default_rng(SEED)
    # He init for ReLU
    W1 = (rng.normal(0, math.sqrt(2.0 / d), (d, HIDDEN))).astype(np.float32)
    b1 = np.zeros(HIDDEN, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / HIDDEN), (HIDDEN, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = F_norm[idx], y[idx]
            # Forward
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            # Backward
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(axis=0)
            gh = g @ W2.T
            gh[a <= 0] = 0.0  # ReLU mask
            grad_W1 = z.T @ gh + L2 * W1
            grad_b1 = gh.sum(axis=0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Fold standardization into first layer weights for faster inference
    # F_norm = (F - f_mean) / f_std  =>  F_norm @ W1 = F @ (W1 / f_std) - f_mean @ (W1 / f_std)
    W1_folded = (W1 / f_std[:, None]).astype(np.float32)
    b1_folded = (b1 - f_mean @ W1_folded).astype(np.float32)

    # Pack weights: magic, d, H, C, f_mean[16], f_std[16], W1_folded[16*16], b1_folded[16], W2[16*2], b2[2]
    magic = 0x414E4F4D  # "MONA" little-endian
    out = struct.pack("<4i", magic, d, HIDDEN, C)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
    out += W1_folded.astype("<f4").tobytes()
    out += b1_folded.astype("<f4").tobytes()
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
    uint32_t k = buf[*pos] | (buf[*pos+1]<<8) | (buf[*pos+2]<<16) | ((uint32_t)buf[*pos+3]<<24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hdr = (int32_t*)wb;
    if (nw < 16 || hdr[0] != 0x414E4F4D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hdr[1], H = hdr[2], C = hdr[3];
    if (d != 16 || H != 16 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 16 + 4L*d + 4L*d + 4L*d*H + 4L*H + 4L*H*C + 4L*C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *f_mean = (const float*)(hdr + 4);
    const float *f_std  = f_mean + d;
    const float *W1     = f_std + d;
    const float *b1     = W1 + (long)d*H;
    const float *W2     = b1 + H;
    const float *b2     = W2 + (long)H*C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16], hidden[16], scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Convert to float
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];

        // Feature computation (must match Python exactly)
        float sum = 0.0f, sqsum = 0.0f;
        float minv = 255.0f, maxv = 0.0f;
        for (int j = 0; j < 64; j++) {
            float v = xf[j];
            sum += v; sqsum += v*v;
            if (v < minv) minv = v;
            if (v > maxv) maxv = v;
        }
        float mean = sum / 64.0f;
        float variance = sqsum / 64.0f - mean*mean;
        if (variance < 0) variance = 0;
        float std = sqrtf(variance);

        float sum_first = 0.0f, sum_second = 0.0f;
        for (int j = 0; j < 32; j++) sum_first += xf[j];
        for (int j = 32; j < 64; j++) sum_second += xf[j];
        float mean_first = sum_first / 32.0f;
        float mean_second = sum_second / 32.0f;

        float max_abs_diff = 0.0f, sum_abs_diff = 0.0f;
        int zero_cross = 0;
        float xc_prev = xf[0] - mean;
        for (int j = 1; j < 64; j++) {
            float xc_curr = xf[j] - mean;
            float diff = xf[j] - xf[j-1];
            float ad = diff >= 0 ? diff : -diff;
            if (ad > max_abs_diff) max_abs_diff = ad;
            sum_abs_diff += ad;
            if (xc_prev * xc_curr < 0) zero_cross++;
            xc_prev = xc_curr;
        }
        float mean_abs_diff = sum_abs_diff / 63.0f;
        float zc_rate = zero_cross / 63.0f;

        // Autocorr lag 1 and 2
        float num1 = 0.0f, num2 = 0.0f, den = 0.0f;
        for (int j = 0; j < 64; j++) {
            float xc = xf[j] - mean;
            den += xc * xc;
        }
        for (int j = 0; j < 63; j++) {
            float xc1 = xf[j] - mean;
            float xc2 = xf[j+1] - mean;
            num1 += xc1 * xc2;
        }
        for (int j = 0; j < 62; j++) {
            float xc1 = xf[j] - mean;
            float xc2 = xf[j+2] - mean;
            num2 += xc1 * xc2;
        }
        float ac1 = (den > 0) ? num1 / den : 0.0f;
        float ac2 = (den > 0) ? num2 / den : 0.0f;

        float energy = sqsum / 64.0f;

        float upper = mean + 2.0f * std;
        float lower = mean - 2.0f * std;
        int cnt_upper = 0, cnt_lower = 0;
        for (int j = 0; j < 64; j++) {
            if (xf[j] > upper) cnt_upper++;
            if (xf[j] < lower) cnt_lower++;
        }
        float frac_upper = cnt_upper / 64.0f;
        float frac_lower = cnt_lower / 64.0f;

        // Pack features in same order as Python
        feat[0] = mean;
        feat[1] = std;
        feat[2] = minv;
        feat[3] = maxv;
        feat[4] = maxv - minv;
        feat[5] = mean_first;
        feat[6] = mean_second;
        feat[7] = mean_first - mean_second;
        feat[8] = max_abs_diff;
        feat[9] = mean_abs_diff;
        feat[10] = zc_rate;
        feat[11] = ac1;
        feat[12] = ac2;
        feat[13] = energy;
        feat[14] = frac_upper;
        feat[15] = frac_lower;

        // Standardize and first layer
        for (int u = 0; u < H; u++) {
            float acc = b1[u];
            for (int j = 0; j < d; j++) {
                float standardized = (feat[j] - f_mean[j]) / f_std[j];
                acc += standardized * W1[j*H + u];
            }
            hidden[u] = acc > 0 ? acc : 0.0f; // ReLU
        }

        // Output layer
        scores[0] = b2[0];
        scores[1] = b2[1];
        for (int u = 0; u < H; u++) {
            scores[0] += hidden[u] * W2[u*C + 0];
            scores[1] += hidden[u] * W2[u*C + 1];
        }

        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```