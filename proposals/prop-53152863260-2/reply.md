```hypothesis
Family: label-tsfeat (time-series feature extraction + small MLP). The three anomaly types (spike, level shift, frequency change) in noisy sinusoids produce distinct signatures in temporal statistics: spikes → large 2nd differences; level shifts → maximal mean-shift (CUSUM); frequency changes → zero-crossing rate differences between halves. A 16-feature vector capturing these plus basic moments, fed to a 32-unit ReLU MLP, should exceed linear/MLP-on-bytes accuracy (0.9695/0.9360) and approach featmlp (0.9785) at lower cost (~2500 insn/item). Failure: dev accuracy ≤ 0.970.
```

```python
import json, math, struct, sys
import numpy as np

F, H = 16, 32
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(x):
    n = x.shape[0]
    xf = x.astype(np.float32) - 128.0
    feats = np.zeros((n, F), dtype=np.float32)
    feats[:, 0] = xf.mean(axis=1)
    feats[:, 1] = xf.std(axis=1)
    feats[:, 2] = xf.max(axis=1)
    feats[:, 3] = xf.min(axis=1)
    d1 = xf[:, 1:] - xf[:, :-1]
    feats[:, 4] = d1.max(axis=1)
    feats[:, 5] = d1.min(axis=1)
    feats[:, 6] = np.abs(d1).max(axis=1)
    feats[:, 7] = d1.std(axis=1)
    d2 = d1[:, 1:] - d1[:, :-1]
    feats[:, 8] = np.abs(d2).max(axis=1)
    feats[:, 9] = (d2 * d2).mean(axis=1)
    zc = ((d1[:, :-1] * d1[:, 1:]) < 0).sum(axis=1)
    feats[:, 10] = zc
    zc_first = ((d1[:, :31] * d1[:, 1:32]) < 0).sum(axis=1)
    zc_second = ((d1[:, 32:] * d1[:, 33:]) < 0).sum(axis=1)
    feats[:, 11] = zc_second - zc_first
    prefix = np.cumsum(xf, axis=1)
    total = prefix[:, -1:]
    t = np.arange(1, 64, dtype=np.float32).reshape(1, -1)
    left_mean = prefix[:, :-1] / t
    right_mean = (total - prefix[:, :-1]) / (64 - t)
    feats[:, 12] = np.abs(left_mean - right_mean).max(axis=1)
    feats[:, 13] = feats[:, 2] + feats[:, 3] - 2 * feats[:, 0]
    max_dev = np.maximum(feats[:, 2] - feats[:, 0], feats[:, 0] - feats[:, 3])
    feats[:, 14] = max_dev / (feats[:, 1] + 1e-6)
    feats[:, 15] = feats[:, 2] - feats[:, 3]
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2 and card["input"]["bytes"] == 64
    X = compute_features(X_bytes)
    f_mean, f_std = X.mean(axis=0), X.std(axis=0) + 1e-6
    X = (X - f_mean) / f_std
    n = X.shape[0]
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    def sg(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            h = xb @ W1 + b1
            h_relu = np.maximum(h, 0)
            g = sg(h_relu @ W2 + b2, yb)
            g_W2 = h_relu.T @ g + L2 * W2
            g_b2 = g.sum(axis=0)
            g_h = g @ W2.T
            g_h[h <= 0] = 0
            g_W1 = xb.T @ g_h + L2 * W1
            g_b1 = g_h.sum(axis=0)
            grads = [g_W1, g_b1, g_W2, g_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    magic = 0x5453464D
    out = struct.pack("<4i", magic, F, H, C)
    out += f_mean.astype("<f4").tobytes() + f_std.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x5453464D) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (C < 1 || C > 256 || F != 16) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + (long)F * 2 * 4 + (long)F * H * 4 + (long)H * 4 + (long)H * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    const float *ptr = (const float *)(hd + 4);
    const float *f_mean = ptr; ptr += F;
    const float *f_std = ptr; ptr += F;
    const float *W1 = ptr; ptr += (long)F * H;
    const float *b1 = ptr; ptr += H;
    const float *W2 = ptr; ptr += (long)H * C;
    const float *b2 = ptr;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float features[16], hidden[32], logits[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j] - 128.0f;
        float sum = 0.0f, maxv = xf[0], minv = xf[0];
        for (int j = 0; j < 64; j++) { sum += xf[j]; if (xf[j] > maxv) maxv = xf[j]; if (xf[j] < minv) minv = xf[j]; }
        float mean = sum / 64.0f;
        float var = 0.0f;
        for (int j = 0; j < 64; j++) { float d = xf[j] - mean; var += d * d; }
        float std = sqrtf(var / 64.0f);
        features[0] = mean; features[1] = std; features[2] = maxv; features[3] = minv;
        float d1[63];
        for (int j = 0; j < 63; j++) d1[j] = xf[j+1] - xf[j];
        float d1_max = d1[0], d1_min = d1[0], d1_abs_max = fabsf(d1[0]), d1_sum = d1[0];
        for (int j = 1; j < 63; j++) {
            if (d1[j] > d1_max) d1_max = d1[j];
            if (d1[j] < d1_min) d1_min = d1[j];
            float ad = fabsf(d1[j]); if (ad > d1_abs_max) d1_abs_max = ad;
            d1_sum += d1[j];
        }
        float d1_mean = d1_sum / 63.0f, d1_var = 0.0f;
        for (int j = 0; j < 63; j++) { float d = d1[j] - d1_mean; d1_var += d * d; }
        float d1_std = sqrtf(d1_var / 63.0f);
        features[4] = d1_max; features[5] = d1_min; features[6] = d1_abs_max; features[7] = d1_std;
        float d2[62];
        for (int j = 0; j < 62; j++) d2[j] = d1[j+1] - d1[j];
        float d2_abs_max = fabsf(d2[0]), d2_sq_sum = d2[0] * d2[0];
        for (int j = 1; j < 62; j++) { float ad = fabsf(d2[j]); if (ad > d2_abs_max) d2_abs_max = ad; d2_sq_sum += d2[j] * d2[j]; }
        features[8] = d2_abs_max; features[9] = d2_sq_sum / 62.0f;
        int zc = 0; for (int j = 0; j < 62; j++) if (d1[j] * d1[j+1] < 0.0f) zc++;
        features[10] = (float)zc;
        int zc_first = 0, zc_second = 0;
        for (int j = 0; j < 31; j++) if (d1[j] * d1[j+1] < 0.0f) zc_first++;
        for (int j = 32; j < 62; j++) if (d1[j] * d1[j+1] < 0.0f) zc_second++;
        features[11] = (float)(zc_second - zc_first);
        float prefix[64]; prefix[0] = xf[0];
        for (int j = 1; j < 64; j++) prefix[j] = prefix[j-1] + xf[j];
        float total = prefix[63], max_shift = 0.0f;
        for (int t = 1; t < 64; t++) {
            float lm = prefix[t-1] / t, rm = (total - prefix[t