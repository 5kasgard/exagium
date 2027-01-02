```hypothesis
Family: msfeat (multi-scale feature MLP). Sinusoidal anomalies manifest at different temporal scales: spikes at lag 1, level shifts at lag 32, frequency changes at mid lags. Handcrafted multi-scale difference statistics (32 features) capture these efficiently; a 32-unit ReLU MLP on top separates classes nonlinearly. This should exceed 0.988 dev accuracy at ~30k instructions/item. Failure: accuracy ≤ 0.980 or cost > 60k instructions.
```
```python
"""msfeat: multi-scale feature MLP for anomaly detection on quantized sinusoids.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Features: 8 global + 6 scales × 4 stats = 32 features.
MLP: 32→32 ReLU→2 softmax. Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights: magic 0x4D534654, n_feat, n_hid, n_cls; float32 feat_mu[32], feat_sd[32], W1[32,32], b1[32], W2[32,2], b2[2]."""
import json, math, struct, sys

import numpy as np

N_HID, SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 32, 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x4D534654  # 'MSFT'
N_FEAT, N_CLS = 32, 2
SCALES = (1, 2, 4, 8, 16, 32)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):  # X: (n, 64) uint8 → (n, 32) float32
    n = X.shape[0]
    x = X.astype(np.float32)
    feats = np.empty((n, N_FEAT), dtype=np.float32)
    # Global features (8)
    feats[:, 0] = x.mean(axis=1)
    feats[:, 1] = x.std(axis=1)
    feats[:, 2] = x.min(axis=1)
    feats[:, 3] = x.max(axis=1)
    feats[:, 4] = x[:, :32].mean(axis=1) - x[:, 32:].mean(axis=1)
    feats[:, 5] = x[:, :16].mean(axis=1) - x[:, 48:].mean(axis=1)
    diff1 = np.diff(x, axis=1)
    feats[:, 6] = (diff1[:, 1:] * diff1[:, :-1] < 0).sum(axis=1).astype(np.float32) / 62.0
    feats[:, 7] = (x[:, :-1] * x[:, 1:]).sum(axis=1) / (x[:, :-1]**2).sum(axis=1).clip(1e-6)
    # Multi-scale difference features (6 scales × 4 = 24)
    col = 8
    for s in SCALES:
        d = x[:, s:] - x[:, :-s]
        ad = np.abs(d)
        feats[:, col] = d.max(axis=1)
        feats[:, col + 1] = d.min(axis=1)
        feats[:, col + 2] = ad.mean(axis=1)
        feats[:, col + 3] = ad.std(axis=1)
        col += 4
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    assert card["input"]["bytes"] == 64 and card["classes"] == 2
    rng = np.random.default_rng(SEED)
    # Features
    Z = extract_features(X)
    # Normalize features
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    Z = ((Z - mu) / sd).astype(np.float32)
    n, d = Z.shape
    assert d == N_FEAT
    # MLP init
    W1 = (rng.uniform(-1, 1, (d, N_HID)) * math.sqrt(6.0 / d)).astype(np.float32)
    b1 = np.zeros(N_HID, np.float32)
    W2 = (rng.uniform(-1, 1, (N_HID, N_CLS)) * math.sqrt(6.0 / N_HID)).astype(np.float32)
    b2 = np.zeros(N_CLS, np.float32)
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
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            # Softmax grad
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            # Backward
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(axis=0)
            gh = g @ W2.T
            gh[a <= 0] = 0.0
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
    # Pack weights
    out = struct.pack("<4i", MAGIC, N_FEAT, N_HID, N_CLS)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* msfeat inference: ./infer weights.bin in.rec N
 * 32 features → 32 ReLU → 2 softmax → argmax. Validates weights size and input bounds. */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x4D534654) { fprintf(stderr, "bad weights\n"); return 3; }
    int n_feat = hd[1], n_hid = hd[2], n_cls = hd[3];
    if (n_feat != 32 || n_hid != 32 || n_cls != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t expected = 16 + 4L * (2 * n_feat + n_feat * n_hid + n_hid + n_hid * n_cls + n_cls);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }
    const float *p = (const float *)(hd + 4);
    const float *feat_mu = p; p += n_feat;
    const float *feat_sd = p; p += n_feat;
    const float *W1 = p; p += n_feat * n_hid;
    const float *b1 = p; p += n_hid;
    const float *W2 = p; p += n_hid * n_cls;
    const float *b2 = p;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[32], hid[32], logits[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        // --- Feature extraction (matches train.py exactly) ---
        float sum = 0, sum2 = 0, minv = 255, maxv = 0;
        for (int j = 0; j < 64; j++) {
            float v = xi[j]; sum += v; sum2 += v * v;
            if (v < minv) minv = v; if (v > maxv) maxv = v;
        }
        float mean = sum / 64.0f;
        float std = sqrtf(sum2 / 64.0f - mean * mean);
        feat[0] = (mean - feat_mu[0]) / feat_sd[0];
        feat[1] = (std - feat_mu[1]) / feat_sd[1];
        feat[2] = (minv - feat_mu[2]) / feat_sd[2];
        feat[3] = (maxv - feat_mu[3]) / feat_sd[3];
        float sum_first32 = 0, sum_last32 = 0, sum_first16 = 0, sum_last16 = 0;
        for (int j = 0; j < 32; j++) sum_first32 += xi[j];
        for (int j = 32; j < 64; j++) sum_last32 += xi[j];
        for (int j = 0; j < 16; j++) sum_first16 += xi[j];
        for (int j = 48; j < 64; j++) sum_last16 += xi[j];
        feat[4] = ((sum_first32 / 32.0f - sum_last32 / 32.0f) - feat_mu[4]) / feat_sd[4];
        feat[5] = ((sum_first16 / 16.0f - sum_last16 / 16.0f) - feat_mu[5]) / feat_sd[5];
        // diff1 for zero-crossing and autocorr
        float diff1[63];
        for (int j = 0; j < 63; j++) diff1[j] = xi[j + 1] - xi[j];
        int zc = 0;
        for (int j = 0; j < 62; j++) if (diff1[j] * diff1[j + 1] < 0) zc++;
        feat[6] = ((zc / 62.0f) - feat_mu[6]) / feat_sd[6];
        float num = 0, den = 0;
        for (int j = 0; j < 63; j++) { num += xi[j] * xi[j + 1]; den += xi[j] * xi[j]; }
        float ac1 = den > 1e-6f ? num / den : 0;
        feat[7] = ((ac1) - feat_mu[7]) / feat_sd[7];
        // Multi-scale differences
        int scales[6] = {1, 2, 4, 8, 16, 32};
        int col = 8;
        for (int si = 0; si < 6; si++) {
            int s = scales[si];
            int len = 64 - s;
            float maxd = -1e9, mind = 1e9, sumad = 0, sumad2 = 0;
            for (int j = 0; j < len; j++) {
                float d = xi[j + s] - xi[j];
                float ad = fabsf(d);
                if (d > maxd) maxd = d;
                if (d < mind) mind = d;
                sumad += ad;
                sumad2 += ad * ad;
            }
            float mean_ad = sumad / len;
            float std_ad = sqrtf(sumad2 / len - mean_ad * mean_ad);
            feat[col] = (maxd - feat_mu[col]) / feat_sd[col]; col++;
            feat[col] = (mind - feat_mu[col]) / feat_sd[col]; col++;
            feat[col] = (mean_ad - feat_mu[col]) / feat_sd[col]; col++;
            feat[col] = (std_ad - feat_mu[col]) / feat_sd[col]; col++;
        }
        // --- MLP forward ---
        for (int h = 0; h < n_hid; h++) {
            float acc = b1[h];
            for (int f = 0; f < n_feat; f++) acc += feat[f] * W1[f * n_hid + h];
            hid[h] = acc > 0 ? acc : 0;
        }
        for (int c = 0; c < n_cls; c++) {
            float acc = b2[c];
            for (int h = 0; h < n_hid; h++) acc += hid[h] * W2[h * n_cls + c];
            logits[c] = acc;
        }
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```