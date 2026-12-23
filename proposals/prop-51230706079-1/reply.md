```hypothesis
Family: label-featlog (feature-based logistic regression).  
Why: The anomalies (spike, level shift, frequency change) produce distinct signatures in simple time-series statistics (max diff, mean shift, zero-crossings, autocorrelation). A logistic regression on 8 handcrafted features captures these with far fewer parameters (8×2 weights) than the 64×256 lookup tables of label-linear, so it should train reliably on 4000 samples and infer extremely fast.  
Failure signal: If dev accuracy is not above label-linear (or similar accuracy at higher CPU cost), the handcrafted features are insufficient and the family should be discarded.
```

```python
"""label-featlog: logistic regression on 8 handcrafted features for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format: magic 0x46454C31, n_feat (8), n_class (2),
float32 feat_mean[8], feat_std[8], weight[8][2], bias[2]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x46454C31  # "FEL1"
N_FEAT = 8
N_CLASS = 2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, N_FEAT), dtype=np.float32)
    xf = X.astype(np.float32)
    # 0: mean
    f[:, 0] = xf.mean(axis=1)
    # 1: std
    f[:, 1] = xf.std(axis=1)
    # 2: max |diff1|
    diff1 = np.abs(xf[:, 1:] - xf[:, :-1])
    f[:, 2] = diff1.max(axis=1)
    # 3: max |diff2|
    diff2 = np.abs(xf[:, 2:] - xf[:, :-2])
    f[:, 3] = diff2.max(axis=1)
    # 4: zero crossings of (x - 128)
    centered = xf - 128.0
    signs = np.sign(centered)
    zero_cross = np.sum((signs[:, 1:] * signs[:, :-1]) < 0, axis=1)
    f[:, 4] = zero_cross.astype(np.float32)
    # 5: mean first half - mean second half
    f[:, 5] = xf[:, :32].mean(axis=1) - xf[:, 32:].mean(axis=1)
    # 6: range
    f[:, 6] = xf.max(axis=1) - xf.min(axis=1)
    # 7: autocorrelation at lag 1 (Pearson)
    xm = xf - f[:, 0:1]
    num = np.sum(xm[:, 1:] * xm[:, :-1], axis=1)
    den = np.sum(xm * xm, axis=1)
    f[:, 7] = np.where(den > 0, num / den, 0.0)
    return f


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == N_CLASS

    # Features
    F = compute_features(X)
    # Normalize features on training set
    feat_mean = F.mean(axis=0).astype(np.float32)
    feat_std = F.std(axis=0).astype(np.float32)
    feat_std[feat_std == 0] = 1.0
    Z = ((F - feat_mean) / feat_std).astype(np.float32)
    n, d = Z.shape
    assert d == N_FEAT

    # Logistic regression weights
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    out = struct.pack("<3i", MAGIC, N_FEAT, N_CLASS)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featlog inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1). */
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
    uint32_t *hdr = (uint32_t *)wb;
    if (hdr[0] != 0x46454C31) { fprintf(stderr, "bad magic\n"); return 3; }
    int n_feat = hdr[1], n_class = hdr[2];
    if (n_feat != 8 || n_class != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t expected = 12 + 8*4 + 8*4 + 8*2*4 + 2*4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    float *feat_mean = (float *)(wb + 12);
    float *feat_std  = feat_mean + 8;
    float *W = feat_std + 8;
    float *b = W + 8*2;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[8];
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Compute features from 64 uint8 bytes
        float sum = 0.0f, sum_sq = 0.0f;
        float min_v = 255.0f, max_v = 0.0f;
        for (int j = 0; j < 64; j++) {
            float v = (float)xi[j];
            sum += v;
            sum_sq += v * v;
            if (v < min_v) min_v = v;
            if (v > max_v) max_v = v;
        }
        float mean = sum / 64.0f;
        float variance = sum_sq / 64.0f - mean * mean;
        float std = (variance > 0) ? sqrtf(variance) : 0.0f;
        feat[0] = mean;
        feat[1] = std;

        // max |diff1|, max |diff2|
        float max_d1 = 0.0f, max_d2 = 0.0f;
        for (int j = 1; j < 64; j++) {
            float d = fabsf((float)xi[j] - (float)xi[j-1]);
            if (d > max_d1) max_d1 = d;
        }
        for (int j = 2; j < 64; j++) {
            float d = fabsf((float)xi[j] - (float)xi[j-2]);
            if (d > max_d2) max_d2 = d;
        }
        feat[2] = max_d1;
        feat[3] = max_d2;

        // zero crossings of (x - 128)
        int zc = 0;
        float prev = (float)xi[0] - 128.0f;
        for (int j = 1; j < 64; j++) {
            float cur = (float)xi[j] - 128.0f;
            if (prev * cur < 0) zc++;
            prev = cur;
        }
        feat[4] = (float)zc;

        // mean first half - mean second half
        float sum_first = 0.0f, sum_second = 0.0f;
        for (int j = 0; j < 32; j++) sum_first += (float)xi[j];
        for (int j = 32; j < 64; j++) sum_second += (float)xi[j];
        feat[5] = sum_first / 32.0f - sum_second / 32.0f;

        // range
        feat[6] = max_v - min_v;

        // autocorrelation lag 1
        float num = 0.0f, den = 0.0f;
        for (int j = 0; j < 64; j++) {
            float d = (float)xi[j] - mean;
            den += d * d;
            if (j < 63) num += d * ((float)xi[j+1] - mean);
        }
        feat[7] = (den > 0) ? num / den : 0.0f;

        // Normalize
        for (int f = 0; f < 8; f++) {
            feat[f] = (feat[f] - feat_mean[f]) / feat_std[f];
        }

        // Linear logits
        float scores[2] = {b[0], b[1]};
        for (int f = 0; f < 8; f++) {
            scores[0] += feat[f] * W[f*2 + 0];
            scores[1] += feat[f] * W[f*2 + 1];
        }

        out_byte = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```