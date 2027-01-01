```hypothesis
We propose a feature-based logistic regression family ("anomfeat2") that computes 12 handcrafted time-series features (mean, std, diff statistics, zero crossings, autocorrelation) from each 64-byte window and trains a linear classifier. This captures the anomaly types (spike, level shift, frequency change) more directly than per-byte linear models, and should achieve higher accuracy at lower inference cost due to the small feature set. If accuracy does not exceed label-linear on dev, the approach fails.
```

```python
import json, math, struct, sys
import numpy as np

# hyperparameters (fixed, chosen a priori)
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
NUM_FEATURES = 12
MAGIC = 0x414E4F4D  # "ANOM"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(x):  # x: (N, 64) uint8
    N = x.shape[0]
    f = np.zeros((N, NUM_FEATURES), dtype=np.float32)
    xf = x.astype(np.float32)
    # 0: mean
    f[:,0] = xf.mean(axis=1)
    # 1: std
    f[:,1] = xf.std(axis=1)
    # differences
    diff = xf[:,1:] - xf[:,:-1]  # (N,63)
    # 2: mean diff
    f[:,2] = diff.mean(axis=1)
    # 3: std diff
    f[:,3] = diff.std(axis=1)
    # 4: max diff
    f[:,4] = diff.max(axis=1)
    # 5: min diff
    f[:,5] = diff.min(axis=1)
    # 6: max abs diff
    f[:,6] = np.abs(diff).max(axis=1)
    # 7: zero crossings of diff
    sign = np.sign(diff)
    zc = ((sign[:,1:] * sign[:,:-1]) < 0).sum(axis=1)
    f[:,7] = zc.astype(np.float32)
    # 8: autocorrelation lag 1
    xm = xf - f[:,0:1]
    num = (xm[:,:-1] * xm[:,1:]).sum(axis=1)
    den = (f[:,1]**2 * 63.0)
    with np.errstate(divide='ignore', invalid='ignore'):
        ac = np.where(den > 0, num / den, 0.0)
    f[:,8] = ac
    # 9: sum of squared diff
    f[:,9] = (diff**2).sum(axis=1)
    # 10: mean absolute diff
    f[:,10] = np.abs(diff).mean(axis=1)
    # 11: range
    f[:,11] = xf.max(axis=1) - xf.min(axis=1)
    return f

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2
    X = extract_features(X_bytes)
    n, d = X.shape
    assert d == NUM_FEATURES

    rng = np.random.default_rng(SEED)
    # weights: (C, d), biases: (C,)
    W = (rng.uniform(-1, 1, (C, d)) * math.sqrt(6.0 / d)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        # logits: (batch, C), yy: (batch,)
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            logits = xb @ W.T + b
            g = softmax_grad(logits, yb)  # (batch, C)
            grad_W = g.T @ xb + L2 * W     # (C, d)
            grad_b = g.sum(axis=0)         # (C,)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9**t)
                v_hat = v / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights.bin
    out = struct.pack("<3i", MAGIC, NUM_FEATURES, C)
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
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
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x414E4F4D) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (d != 12 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 12 + 4L * d * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W = (const float *)(wb + 12);
    const float *b = (const float *)(wb + 12 + 4L * d * C);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[12], score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // compute features
        float sum = 0.0f, sum2 = 0.0f;
        for (int j = 0; j < 64; j++) {
            float v = xi[j];
            sum += v;
            sum2 += v * v;
        }
        float mean = sum / 64.0f;
        float variance = sum2 / 64.0f - mean * mean;
        float std = variance > 0.0f ? sqrtf(variance) : 0.0f;
        feat[0] = mean;
        feat[1] = std;

        // differences
        float diff_sum = 0.0f, diff_sum2 = 0.0f;
        float diff_max = -256.0f, diff_min = 256.0f, max_abs_diff = 0.0f;
        float prev_diff = 0.0f;
        int zero_cross = 0;
        float ac_num = 0.0f;
        float sum_sq_diff = 0.0f, sum_abs_diff = 0.0f;
        float xmin = 255.0f, xmax = 0.0f;
        for (int j = 0; j < 64; j++) {
            float v = xi[j];
            if (v < xmin) xmin = v;
            if (v > xmax) xmax = v;
        }
        for (int j = 0; j < 63; j++) {
            float d = xi[j+1] - xi[j];
            diff_sum += d;
            diff_sum2 += d * d;
            if (d > diff_max) diff_max = d;
            if (d < diff_min) diff_min = d;
            float ad = fabsf(d);
            if (ad > max_abs_diff) max_abs_diff = ad;
            sum_sq_diff += d * d;
            sum_abs_diff += ad;
            if (j > 0) {
                if (prev_diff * d < 0.0f) zero_cross++;
            }
            prev_diff = d;
            ac_num += (xi[j] - mean) * (xi[j+1] - mean);
        }
        float mean_diff = diff_sum / 63.0f;
        float diff_variance = diff_sum2 / 63.0f - mean_diff * mean_diff;
        float std_diff = diff_variance > 0.0f ? sqrtf(diff_variance) : 0.0f;
        float ac_den = variance * 63.0f;
        float ac = (ac_den > 0.0f) ? ac_num / ac_den : 0.0f;

        feat[2] = mean_diff;
        feat[3] = std_diff;
        feat[4] = diff_max;
        feat[5] = diff_min;
        feat[6] = max_abs_diff;
        feat[7] = (float)zero_cross;
        feat[8] = ac;
        feat[9] = sum_sq_diff;
        feat[10] = sum_abs_diff / 63.0f;
        feat[11] = xmax - xmin;

        // linear classification
        for (int c = 0; c < C; c++) {
            float s = b[c];
            const float *w = W + c * d;
            for (int j = 0; j < d; j++) s += feat[j] * w[j];
            score[c] = s;
        }
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```