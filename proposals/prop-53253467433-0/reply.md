```hypothesis
Family: featmlp (hand-crafted temporal features + small MLP). Normal windows are quantized noisy sinusoids; anomalies are spikes, level shifts, or frequency changes. Features: mean, std, min, max, mean|diff1|, max|diff1|, std(diff1), max|diff2|, mean|diff2|, autocorr lags 1-4, zero-crossing rate of diff1, outlier fractions of diff1/diff2 (|val|>4σ). These capture all three anomaly types cheaply. A 32-unit ReLU MLP on 16 features should beat linear (0.9695) and approach 0.988 at ~3k insn/item. Failure: if features don't separate classes or MLP overfits the 10% anomaly rate.
```
```python
"""featmlp: hand-crafted temporal features + 1-hidden-layer MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x46454154, n_feat, n_hid, n_cls; float32 feat_mean[16], feat_std[16], W1[16][32], b1[32], W2[32][2], b2[2]."""
import json, math, struct, sys

import numpy as np

SEED = 1
N_HID = 32
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
VAL_FRAC = 0.2  # last 20% for validation (card's tuning split)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X):  # X: (n, 64) uint8 -> (n, 16) float32
    n = X.shape[0]
    f = np.zeros((n, 16), dtype=np.float32)
    x = X.astype(np.float32)
    for i in range(n):
        xi = x[i]
        mean_x = xi.mean()
        std_x = xi.std()
        if std_x == 0:
            std_x = 1.0
        diff1 = xi[1:] - xi[:-1]          # 63
        diff2 = diff1[1:] - diff1[:-1]    # 62
        std_d1 = diff1.std()
        if std_d1 == 0:
            std_d1 = 1.0
        std_d2 = diff2.std()
        if std_d2 == 0:
            std_d2 = 1.0
        # 0: mean, 1: std, 2: min, 3: max
        f[i, 0] = mean_x
        f[i, 1] = std_x
        f[i, 2] = xi.min()
        f[i, 3] = xi.max()
        # 4: mean|diff1|, 5: max|diff1|, 6: std(diff1)
        f[i, 4] = np.abs(diff1).mean()
        f[i, 5] = np.abs(diff1).max()
        f[i, 6] = std_d1
        # 7: max|diff2|, 8: mean|diff2|
        f[i, 7] = np.abs(diff2).max()
        f[i, 8] = np.abs(diff2).mean()
        # 9-12: autocorr lags 1-4
        for lag in range(1, 5):
            if lag < 64:
                num = ((xi[:64-lag] - mean_x) * (xi[lag:] - mean_x)).sum()
                den = (64 - lag) * std_x * std_x
                f[i, 8+lag] = num / den if den != 0 else 0.0
        # 13: zero-crossing rate of diff1
        zc = ((diff1[:-1] * diff1[1:]) < 0).sum()
        f[i, 13] = zc / 62.0
        # 14: outlier fraction diff1 (|d| > 4*std_d1)
        f[i, 14] = (np.abs(diff1) > 4 * std_d1).mean()
        # 15: outlier fraction diff2 (|d| > 4*std_d2)
        f[i, 15] = (np.abs(diff2) > 4 * std_d2).mean()
    return f

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]
    assert n == 4000 and card["input"]["bytes"] == 64

    # Extract features
    F = extract_features(X_bytes)

    # Split: first 80% train, last 20% val (card's tuning split)
    n_val = int(n * VAL_FRAC)
    n_tr = n - n_val
    F_tr, F_val = F[:n_tr], F[n_tr:]
    y_tr, y_val = y[:n_tr], y[n_tr:]

    # Normalize features using training statistics
    feat_mean = F_tr.mean(axis=0).astype(np.float32)
    feat_std = F_tr.std(axis=0).astype(np.float32)
    feat_std[feat_std == 0] = 1.0
    F_tr_n = (F_tr - feat_mean) / feat_std
    F_val_n = (F_val - feat_mean) / feat_std

    rng = np.random.default_rng(SEED)
    # Initialize weights
    W1 = (rng.uniform(-1, 1, (16, N_HID)) * math.sqrt(6.0 / 16)).astype(np.float32)
    b1 = np.zeros(N_HID, np.float32)
    W2 = (rng.uniform(-1, 1, (N_HID, C)) * math.sqrt(6.0 / N_HID)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(Z):
        a = Z @ W1 + b1
        h = np.maximum(a, 0)
        logits = h @ W2 + b2
        return logits, h, a

    def softmax_grad(logits, yy):
        P = np.exp(logits - logits.max(axis=1, keepdims=True))
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    best_val_acc = 0
    best_params = None

    for epoch in range(EPOCHS):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s+BATCH]
            Z, yy = F_tr_n[idx], y_tr[idx]
            logits, h, a = forward(Z)
            g = softmax_grad(logits, yy)
            gh = (g @ W2.T) * (a > 0)
            grads = [
                Z.T @ gh + L2 * W1,
                gh.sum(0),
                h.T @ g + L2 * W2,
                g.sum(0)
            ]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # Validation accuracy
        val_logits = F_val_n @ W1 + b1
        val_h = np.maximum(val_logits, 0)
        val_logits2 = val_h @ W2 + b2
        val_pred = val_logits2.argmax(axis=1)
        val_acc = (val_pred == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]

    # Retrain on all data with best initialization? No, just use best_params and continue training on all data.
    # Simpler: restore best and train a few more epochs on all data.
    if best_params is not None:
        params = best_params
        W1, b1, W2, b2 = params
        state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
        t = 0
        F_all_n = (F - feat_mean) / feat_std
        for epoch in range(10):
            order = rng.permutation(n)
            for s in range(0, n, BATCH):
                idx = order[s:s+BATCH]
                Z, yy = F_all_n[idx], y[idx]
                logits, h, a = forward(Z)
                g = softmax_grad(logits, yy)
                gh = (g @ W2.T) * (a > 0)
                grads = [
                    Z.T @ gh + L2 * W1,
                    gh.sum(0),
                    h.T @ g + L2 * W2,
                    g.sum(0)
                ]
                t += 1
                for i, (p, gr) in enumerate(zip(params, grads)):
                    m, v = state[i]
                    m *= 0.9; m += 0.1 * gr
                    v *= 0.999; v += 0.001 * gr * gr
                    m_hat = m / (1 - 0.9 ** t)
                    v_hat = v / (1 - 0.999 ** t)
                    p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    magic = 0x46454154  # 'FEAT'
    out = struct.pack("<4I", magic, 16, N_HID, C)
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
/* featmlp infer: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0/1). */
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
    uint32_t *hd = (uint32_t *)wb;
    if (nw < 16 || hd[0] != 0x46454154) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_feat = hd[1], n_hid = hd[2], n_cls = hd[3];
    if (n_feat != 16 || n_hid != 32 || n_cls != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t exp = 16 + 4L * (n_feat + n_feat + n_feat * n_hid + n_hid + n_hid * n_cls + n_cls);
    if (nw != (long)exp) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, exp); return 3; }

    const float *feat_mean = (const float *)(hd + 4);
    const float *feat_std  = feat_mean + n_feat;
    const float *W1 = feat_std + n_feat;
    const float *b1 = W1 + (long)n_feat * n_hid;
    const float *W2 = b1 + n_hid;
    const float *b2 = W2 + (long)n_hid * n_cls;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16], hid[32], logits[2];
    unsigned char xi[64];
    float diff1[63], diff2[62];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *rec = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        memcpy(xi, rec, 64);

        // Compute features
        float mean_x = 0.0f;
        for (int j = 0; j < 64; j++) mean_x += xi[j];
        mean_x /= 64.0f;
        float std_x = 0.0f, min_x = 255.0f, max_x = 0.0f;
        for (int j = 0; j < 64; j++) {
            float v = xi[j];
            float d = v - mean_x;
            std_x += d * d;
            if (v < min_x) min_x = v;
            if (v > max_x) max_x = v;
        }
        std_x = sqrtf(std_x / 64.0f);
        if (std_x == 0.0f) std_x = 1.0f;

        for (int j = 0; j < 63; j++) diff1[j] = xi[j+1] - xi[j];
        for (int j = 0; j < 62; j++) diff2[j] = diff1[j+1] - diff1[j];

        float mean_ad1 = 0.0f, max_ad1 = 0.0f, std_d1 = 0.0f;
        for (int j = 0; j < 63; j++) {
            float ad = fabsf(diff1[j]);
            mean_ad1 += ad;
            if (ad > max_ad1) max_ad1 = ad;
            std_d1 += diff1[j] * diff1[j];
        }
        mean_ad1 /= 63.0f;
        std_d1 = sqrtf(std_d1 / 63.0f);
        if (std_d1 == 0.0f) std_d1 = 1.0f;

        float max_ad2 = 0.0f, mean_ad2 = 0.0f;
        for (int j = 0; j < 62; j++) {
            float ad = fabsf(diff2[j]);
            max_ad2 = fmaxf(max_ad2, ad);
            mean_ad2 += ad;
        }
        mean_ad2 /= 62.0f;

        // Autocorr lags 1-4
        float acf[4] = {0};
        for (int lag = 1; lag <= 4; lag++) {
            float num = 0.0f;
            for (int j = 0; j < 64 - lag; j++) {
                num += (xi[j] - mean_x) * (xi[j+lag] - mean_x);
            }
            float den = (64 - lag) * std_x * std_x;
            acf[lag-1] = (den != 0.0f) ? num / den : 0.0f;
        }

        // Zero-crossing rate of diff1
        int zc = 0;
        for (int j = 0; j < 62; j++) if (diff1[j] * diff1[j+1] < 0) zc++;
        float zcr = zc / 62.0f;

        // Outlier fractions
        int out1 = 0, out2 = 0;
        float thr1 = 4.0f * std_d1;
        for (int j = 0; j < 63; j++) if (fabsf(diff1[j]) > thr1) out1++;
        float thr2 = 4.0f * sqrtf(0.0f); // compute std_d2
        float std_d2 = 0.0f;
        for (int j = 0; j < 62; j++) std_d2 += diff2[j] * diff2[j];
        std_d2 = sqrtf(std_d2 / 62.0f);
        if (std_d2 == 0.0f) std_d2 = 1.0f;
        thr2 = 4.0f * std_d2;
        for (int j = 0; j < 62; j++) if (fabsf(diff2[j]) > thr2) out2++;
        float out_frac1 = out1 / 63.0f;
        float out_frac2 = out2 / 62.0f;

        // Pack features
        feat[0] = mean_x;
        feat[1] = std_x;
        feat[2] = min_x;
        feat[3] = max_x;
        feat[4] = mean_ad1;
        feat[5] = max_ad1;
        feat[6] = std_d1;
        feat[7] = max_ad2;
        feat[8] = mean_ad2;
        feat[9] = acf[0];
        feat[10] = acf[1];
        feat[11] = acf[2];
        feat[12] = acf[3];
        feat[13] = zcr;
        feat[14] = out_frac1;
        feat[15] = out_frac2;

        // Normalize
        for (int j = 0; j < 16; j++) {
            float s = feat_std[j];
            feat[j] = (s != 0.0f) ? (feat[j] - feat_mean[j]) / s : 0.0f;
        }

        // Hidden layer: ReLU(feat * W1 + b1)
        for (int h = 0; h < 32; h++) {
            float sum = b1[h];
            for (int f = 0; f < 16; f++) sum += feat[f] * W1[(long)f * 32 + h];
            hid[h] = sum > 0.0f ? sum : 0.0f;
        }

        // Output layer
        for (int c = 0; c < 2; c++) {
            float sum = b2[c];
            for (int h = 0; h < 32; h++) sum += hid[h] * W2[(long)h * 2 + c];
            logits[c] = sum;
        }

        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```