```hypothesis
The anomalies (spike, level shift, frequency change) manifest as distinct statistical deviations in the 64-sample window. A small set of handcrafted time-series features (mean, variance, range, first differences, autocorrelation, zero-crossings) captures these deviations efficiently. A tiny MLP (10 features → 8 ReLU → 2 classes) on these features should achieve >0.98 accuracy with very low inference cost (one pass over 64 bytes + two small dense layers). If accuracy is below label-linear (~0.97) or inference cost exceeds 10k instructions/item, the approach fails.
```

```python
"""statmlp: statistical features + tiny MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only."""
import json, math, struct, sys
import numpy as np

SEED = 1
LR, L2, BATCH, MAX_EPOCHS = 1e-2, 1e-4, 64, 200
HIDDEN = 8          # hidden units (0 = linear)
N_FEAT = 10         # number of handcrafted features

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def byte_to_float(b):
    # inverse of (x+4)/8*255 clipped to 0..255
    return (b.astype(np.float32) / 255.0) * 8.0 - 4.0

def extract_features(X_bytes):
    # X_bytes: (n, 64) uint8
    n = X_bytes.shape[0]
    x = byte_to_float(X_bytes)          # (n, 64) float32
    feat = np.zeros((n, N_FEAT), dtype=np.float32)
    # 0: mean
    feat[:, 0] = x.mean(axis=1)
    # 1: std
    feat[:, 1] = x.std(axis=1)
    # 2: max
    feat[:, 2] = x.max(axis=1)
    # 3: min
    feat[:, 3] = x.min(axis=1)
    # 4: range
    feat[:, 4] = feat[:, 2] - feat[:, 3]
    # 5: mean absolute first difference
    diff = np.abs(x[:, 1:] - x[:, :-1])
    feat[:, 5] = diff.mean(axis=1)
    # 6: max absolute first difference
    feat[:, 6] = diff.max(axis=1)
    # 7: autocorrelation at lag 1
    xm = x - feat[:, 0:1]
    num = (xm[:, 1:] * xm[:, :-1]).sum(axis=1)
    den = (xm * xm).sum(axis=1) + 1e-8
    feat[:, 7] = num / den
    # 8: zero crossings of demeaned signal
    signs = np.sign(xm)
    # ignore zeros
    signs[signs == 0] = 1
    zc = (signs[:, 1:] != signs[:, :-1]).sum(axis=1)
    feat[:, 8] = zc
    # 9: energy (mean square)
    feat[:, 9] = (x * x).mean(axis=1)
    return feat

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]

    # extract features
    F = extract_features(X_bytes)

    # normalize features (mean 0, std 1) on training set
    f_mean = F.mean(axis=0)
    f_std = F.std(axis=0) + 1e-8
    F = (F - f_mean) / f_std

    rng = np.random.default_rng(SEED)
    if HIDDEN:
        W1 = (rng.uniform(-1, 1, (N_FEAT, HIDDEN)) * math.sqrt(6.0 / N_FEAT)).astype(np.float32)
        b1 = np.zeros(HIDDEN, np.float32)
        W2 = (rng.uniform(-1, 1, (HIDDEN, C)) * math.sqrt(6.0 / HIDDEN)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [W1, b1, W2, b2]
    else:
        W = (rng.uniform(-1, 1, (N_FEAT, C)) * math.sqrt(6.0 / N_FEAT)).astype(np.float32)
        b = np.zeros(C, np.float32)
        params = [W, b]

    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = F[idx], y[idx]
            # forward
            if HIDDEN:
                a = z @ W1 + b1
                h = np.maximum(a, 0)
                logits = h @ W2 + b2
            else:
                logits = z @ W + b
            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_out = (probs / len(yy)).astype(np.float32)
            # backward
            if HIDDEN:
                grad_W2 = h.T @ grad_out + L2 * W2
                grad_b2 = grad_out.sum(axis=0)
                grad_h = grad_out @ W2.T
                grad_h[a <= 0] = 0.0
                grad_W1 = z.T @ grad_h + L2 * W1
                grad_b1 = grad_h.sum(axis=0)
                grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            else:
                grad_W = z.T @ grad_out + L2 * W
                grad_b = grad_out.sum(axis=0)
                grads = [grad_W, grad_b]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    # magic: 0x53544154 ("STAT"), n_feat, hidden, classes
    out = struct.pack("<4i", 0x53544154, N_FEAT, HIDDEN, C)
    # feature normalization
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
    # model parameters
    if HIDDEN:
        out += params[0].astype("<f4").tobytes()  # W1
        out += params[1].astype("<f4").tobytes()  # b1
        out += params[2].astype("<f4").tobytes()  # W2
        out += params[3].astype("<f4").tobytes()  # b2
    else:
        out += params[0].astype("<f4").tobytes()  # W
        out += params[1].astype("<f4").tobytes()  # b
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* statmlp inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: one byte class (0/1). */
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
    if (nw < 16 || hd[0] != 0x53544154) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_feat = hd[1], hidden = hd[2], C = hd[3];
    if (n_feat != 10 || C != 2 || hidden < 0) { fprintf(stderr, "bad header dims\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *f_mean = p; p += n_feat;
    const float *f_std  = p; p += n_feat;

    const float *W1 = NULL, *b1 = NULL, *W2 = NULL, *b2 = NULL, *W = NULL, *b = NULL;
    if (hidden) {
        W1 = p; p += (long)n_feat * hidden;
        b1 = p; p += hidden;
        W2 = p; p += (long)hidden * C;
        b2 = p;
    } else {
        W = p; p += (long)n_feat * C;
        b = p;
    }
    long expected = 16 + 4L * (2 * n_feat + (hidden ? (long)n_feat * hidden + hidden + (long)hidden * C + C : (long)n_feat * C + C));
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[10];
    float hidden_buf[8];  // max hidden=8
    float logits[2];
    float byte_to_float[256];
    for (int i = 0; i < 256; i++) byte_to_float[i] = (i / 255.0f) * 8.0f - 4.0f;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // convert to float and compute features in one pass
        float sum = 0, sum2 = 0, maxv = -1e9, minv = 1e9;
        float prev = byte_to_float[xi[0]];
        sum += prev; sum2 += prev * prev;
        if (prev > maxv) maxv = prev; if (prev < minv) minv = prev;
        float mean_abs_diff = 0, max_abs_diff = 0;
        float autocorr_num = 0;
        int zero_cross = 0;
        float prev_demean = 0; // will fill after mean known

        // first pass: compute mean, max, min, and store demeaned values? We'll do two passes for simplicity (64 is tiny).
        float samples[64];
        for (int j = 0; j < 64; j++) {
            samples[j] = byte_to_float[xi[j]];
            sum += samples[j];
            sum2 += samples[j] * samples[j];
            if (samples[j] > maxv) maxv = samples[j];
            if (samples[j] < minv) minv = samples[j];
        }
        float mean = sum / 64.0f;
        float std = sqrtf(sum2 / 64.0f - mean * mean);
        if (std < 1e-8) std = 1e-8;

        // second pass for differences, autocorr, zero crossings
        float prev_d = samples[0] - mean;
        for (int j = 1; j < 64; j++) {
            float d = samples[j] - mean;
            float diff = fabsf(samples[j] - samples[j-1]);
            mean_abs_diff += diff;
            if (diff > max_abs_diff) max_abs_diff = diff;
            autocorr_num += d * prev_d;
            if ((prev_d > 0 && d < 0) || (prev_d < 0 && d > 0)) zero_cross++;
            prev_d = d;
        }
        mean_abs_diff /= 63.0f;
        float autocorr = autocorr_num / (64.0f * std * std);
        float energy = sum2 / 64.0f;

        // feature vector
        feat[0] = mean;
        feat[1] = std;
        feat[2] = maxv;
        feat[3] = minv;
        feat[4] = maxv - minv;
        feat[5] = mean_abs_diff;
        feat[6] = max_abs_diff;
        feat[7] = autocorr;
        feat[8] = (float)zero_cross;
        feat[9] = energy;

        // normalize
        for (int j = 0; j < 10; j++) feat[j] = (feat[j] - f_mean[j]) / f_std[j];

        // forward
        if (hidden) {
            for (int h = 0; h < hidden; h++) {
                float acc = b1[h];
                for (int j = 0; j < 10; j++) acc += feat[j] * W1[j * hidden + h];
                hidden_buf[h] = acc > 0 ? acc : 0;
            }
            for (int c = 0; c < 2; c++) {
                float acc = b2[c];
                for (int h = 0; h < hidden; h++) acc += hidden_buf[h] * W2[h * 2 + c];
                logits[c] = acc;
            }
        } else {
            for (int c = 0; c < 2; c++) {
                float acc = b[c];
                for (int j = 0; j < 10; j++) acc += feat[j] * W[j * 2 + c];
                logits[c] = acc;
            }
        }
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```