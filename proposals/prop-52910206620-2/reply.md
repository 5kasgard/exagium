```hypothesis
We propose a new family "label-statmlp" that extracts 16 statistical features from each 64-byte window (global mean/std/min/max/range, first/second difference statistics, and half-window mean/std/max-diff) and classifies with a tiny MLP (16 ReLU hidden units). This captures spike, level-shift, and frequency-change anomalies better than raw-byte linear models while staying extremely fast: feature extraction is O(64) and the MLP has only ~1.7K parameters. If dev accuracy does not beat label-linear (0.9695) or inference cost exceeds 5000 instructions/item, the hypothesis is falsified.
```
```python
import json, math, struct, sys
import numpy as np

# Fixed hyperparameters
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
H = 16          # hidden units
F = 16          # number of features
C = 2           # classes

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(x):  # x: uint8[64] -> float32[16]
    xf = x.astype(np.float32)
    feats = np.empty(F, dtype=np.float32)
    # 1: mean
    feats[0] = xf.mean()
    # 2: std
    feats[1] = xf.std()
    # 3: min
    feats[2] = xf.min()
    # 4: max
    feats[3] = xf.max()
    # 5: range
    feats[4] = feats[3] - feats[2]
    # first differences
    diff1 = xf[1:] - xf[:-1]           # length 63
    abs_diff1 = np.abs(diff1)
    # 6: mean absolute first diff
    feats[5] = abs_diff1.mean()
    # 7: max absolute first diff
    feats[6] = abs_diff1.max()
    # 8: mean first diff
    feats[7] = diff1.mean()
    # second differences
    diff2 = xf[2:] - 2*xf[1:-1] + xf[:-2]  # length 62
    abs_diff2 = np.abs(diff2)
    # 9: mean absolute second diff
    feats[8] = abs_diff2.mean()
    # 10: max absolute second diff
    feats[9] = abs_diff2.max()
    # first half (0..31)
    first = xf[:32]
    last = xf[32:]
    # 11: mean first half
    feats[10] = first.mean()
    # 12: mean second half
    feats[11] = last.mean()
    # 13: std first half
    feats[12] = first.std()
    # 14: std second half
    feats[13] = last.std()
    # 15: max abs first diff in first half
    feats[14] = np.abs(first[1:] - first[:-1]).max()
    # 16: max abs first diff in second half
    feats[15] = np.abs(last[1:] - last[:-1]).max()
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64
    assert card["classes"] == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Extract features for all training samples
    X_feat = np.empty((n, F), dtype=np.float32)
    for i in range(n):
        X_feat[i] = extract_features(X_bytes[i])

    # Normalize features
    feat_mean = X_feat.mean(axis=0)
    feat_std = X_feat.std(axis=0) + 1e-8
    X_norm = (X_feat - feat_mean) / feat_std

    # Initialize weights
    rng = np.random.default_rng(SEED)
    # He uniform for ReLU
    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_norm[idx], y[idx]
            # Forward
            h = xb @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2
            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            grad_out = (probs / len(yb)).astype(np.float32)
            # Backprop
            grad_h_relu = grad_out @ W2.T
            grad_h = grad_h_relu * (h > 0)
            grad_W2 = h_relu.T @ grad_out + L2 * W2
            grad_b2 = grad_out.sum(axis=0)
            grad_W1 = xb.T @ grad_h + L2 * W1
            grad_b1 = grad_h.sum(axis=0)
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

    # Save weights
    magic = 0x53544D4C  # 'STML'
    out = struct.pack("<4i", magic, F, H, C)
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
    uint32_t k = buf[*pos] | (buf[*pos+1]<<8) | (buf[*pos+2]<<16) | ((uint32_t)buf[*pos+3]<<24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, (k>>8)&255, (k>>16)&255, (k>>24)&255};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

// compute 16 features from 64 bytes (uint8) into float array
static void compute_features(const unsigned char *x, float *feat) {
    float xf[64];
    for (int i = 0; i < 64; i++) xf[i] = (float)x[i];

    // 1: mean
    float sum = 0.0f;
    for (int i = 0; i < 64; i++) sum += xf[i];
    feat[0] = sum / 64.0f;

    // 2: std
    float mean = feat[0];
    float var = 0.0f;
    for (int i = 0; i < 64; i++) { float d = xf[i] - mean; var += d*d; }
    feat[1] = sqrtf(var / 64.0f);

    // 3: min, 4: max
    float mn = xf[0], mx = xf[0];
    for (int i = 1; i < 64; i++) {
        if (xf[i] < mn) mn = xf[i];
        if (xf[i] > mx) mx = xf[i];
    }
    feat[2] = mn;
    feat[3] = mx;
    // 5: range
    feat[4] = mx - mn;

    // first differences
    float diff1[63], abs_diff1[63];
    for (int i = 0; i < 63; i++) {
        diff1[i] = xf[i+1] - xf[i];
        abs_diff1[i] = fabsf(diff1[i]);
    }
    // 6: mean abs first diff
    float sum_abs1 = 0.0f;
    for (int i = 0; i < 63; i++) sum_abs1 += abs_diff1[i];
    feat[5] = sum_abs1 / 63.0f;
    // 7: max abs first diff
    float max_abs1 = abs_diff1[0];
    for (int i = 1; i < 63; i++) if (abs_diff1[i] > max_abs1) max_abs1 = abs_diff1[i];
    feat[6] = max_abs1;
    // 8: mean first diff
    float sum_diff1 = 0.0f;
    for (int i = 0; i < 63; i++) sum_diff1 += diff1[i];
    feat[7] = sum_diff1 / 63.0f;

    // second differences
    float diff2[62], abs_diff2[62];
    for (int i = 0; i < 62; i++) {
        diff2[i] = xf[i+2] - 2.0f*xf[i+1] + xf[i];
        abs_diff2[i] = fabsf(diff2[i]);
    }
    // 9: mean abs second diff
    float sum_abs2 = 0.0f;
    for (int i = 0; i < 62; i++) sum_abs2 += abs_diff2[i];
    feat[8] = sum_abs2 / 62.0f;
    // 10: max abs second diff
    float max_abs2 = abs_diff2[0];
    for (int i = 1; i < 62; i++) if (abs_diff2[i] > max_abs2) max_abs2 = abs_diff2[i];
    feat[9] = max_abs2;

    // first half (0..31)
    float first[32], last[32];
    for (int i = 0; i < 32; i++) { first[i] = xf[i]; last[i] = xf[i+32]; }

    // 11: mean first half
    float sum_first = 0.0f, sum_last = 0.0f;
    for (int i = 0; i < 32; i++) { sum_first += first[i]; sum_last += last[i]; }
    feat[10] = sum_first / 32.0f;
    feat[11] = sum_last / 32.0f;

    // 12: std first half
    float mean_first = feat[10], mean_last = feat[11];
    float var_first = 0.0f, var_last = 0.0f;
    for (int i = 0; i < 32; i++) {
        float d = first[i] - mean_first; var_first += d*d;
        d = last[i] - mean_last; var_last += d*d;
    }
    feat[12] = sqrtf(var_first / 32.0f);
    feat[13] = sqrtf(var_last / 32.0f);

    // 13: max abs first diff in first half (index 14)
    float max_abs_first = 0.0f;
    for (int i = 0; i < 31; i++) {
        float ad = fabsf(first[i+1] - first[i]);
        if (ad > max_abs_first) max_abs_first = ad;
    }
    feat[14] = max_abs_first;
    // 14: max abs first diff in second half (index 15)
    float max_abs_last = 0.0f;
    for (int i = 0; i < 31; i++) {
        float ad = fabsf(last[i+1] - last[i]);
        if (ad > max_abs_last) max_abs_last = ad;
    }
    feat[15] = max_abs_last;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hdr = (uint32_t *)wb;
    if (hdr[0] != 0x53544D4C) { fprintf(stderr, "bad magic\n"); return 3; }
    int F = (int)hdr[1], H = (int)hdr[2], C = (int)hdr[3];
    if (F != 16 || H != 16 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }

    // expected size: 16 (header) + 4*F*2 (mean,std) + 4*F*H + 4*H + 4*H*C + 4*C
    long expected = 16 + 4L*F*2 + 4L*F*H + 4L*H + 4L*H*C + 4L*C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *ptr = (float *)(wb + 16);
    float *feat_mean = ptr; ptr += F;
    float *feat_std  = ptr; ptr += F;
    float *W1 = ptr; ptr += F*H;
    float *b1 = ptr; ptr += H;
    float *W2 = ptr; ptr += H*C;
    float *b2 = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float feat[16];
    float norm_feat[16];
    float hidden[16];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        compute_features(xi, feat);
        for (int j = 0; j < F; j++) norm_feat[j] = (feat[j] - feat_mean[j]) / feat_std[j];

        // hidden = relu(norm_feat @ W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int j = 0; j < F; j++) sum += norm_feat[j] * W1[j*H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        // logits = hidden @ W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[h*C + c];
            logits[c] = sum;
        }
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```