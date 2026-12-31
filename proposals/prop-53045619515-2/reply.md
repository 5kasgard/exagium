```hypothesis
We propose a feature-based MLP family "label-featmlp". It computes 11 statistical features from the 64-byte window (mean, std, max, min, range, mean absolute diff, max absolute diff, high/low counts, mean squared diff, autocovariance) and feeds them into a small MLP (one hidden layer, ReLU). This captures the temporal anomalies (spike, level shift, frequency change) more efficiently than per-byte linear model, achieving higher accuracy with far fewer parameters and lower inference cost. If dev accuracy does not exceed label-linear by at least 0.5%, the approach fails.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
GRID = {
    'H': [8, 16, 32],
    'lr': [0.01, 0.003],
    'L2': [1e-4, 1e-3],
}
EPOCHS_SEARCH = 30
EPOCHS_FULL = 50
BATCH = 64

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def dequantize(bytes_arr):
    # bytes_arr: (n, 64) uint8
    return (bytes_arr.astype(np.float32) / 255.0) * 8.0 - 4.0

def extract_features(v):
    # v: (n, 64) float32 in [-4,4]
    n = v.shape[0]
    feats = np.zeros((n, 11), dtype=np.float32)
    # 1: mean
    feats[:,0] = v.mean(axis=1)
    # 2: std
    feats[:,1] = v.std(axis=1)
    # 3: max
    feats[:,2] = v.max(axis=1)
    # 4: min
    feats[:,3] = v.min(axis=1)
    # 5: range
    feats[:,4] = feats[:,2] - feats[:,3]
    # first differences
    diff = v[:,1:] - v[:,:-1]  # (n, 63)
    abs_diff = np.abs(diff)
    # 6: mean absolute diff
    feats[:,5] = abs_diff.mean(axis=1)
    # 7: max absolute diff
    feats[:,6] = abs_diff.max(axis=1)
    # 8: count high (>3.5)
    feats[:,7] = (v > 3.5).sum(axis=1)
    # 9: count low (<-3.5)
    feats[:,8] = (v < -3.5).sum(axis=1)
    # 10: mean squared diff
    feats[:,9] = (diff * diff).mean(axis=1)
    # 11: autocovariance at lag 1
    v_centered = v - feats[:,0:1]
    cov = (v_centered[:,:-1] * v_centered[:,1:]).sum(axis=1) / 63.0
    feats[:,10] = cov
    return feats

def normalize(feats, mean=None, std=None):
    if mean is None:
        mean = feats.mean(axis=0)
        std = feats.std(axis=0)
        std[std == 0] = 1.0
    return (feats - mean) / std, mean, std

def softmax(logits):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)

def train_mlp(X, y, H, lr, L2, epochs, rng, verbose=False):
    n, F = X.shape
    C = 2
    if H > 0:
        W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [W1, b1, W2, b2]
    else:
        W1 = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
        b1 = np.zeros(C, np.float32)
        params = [W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x, yy = X[idx], y[idx]
            if H > 0:
                a = x @ W1 + b1
                h = np.maximum(a, 0)
                logits = h @ W2 + b2
            else:
                logits = x @ W1 + b1
            P = softmax(logits)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            if H > 0:
                gh = g @ W2.T * (a > 0)
                grads = [
                    x.T @ gh + L2 * W1,
                    gh.sum(0),
                    h.T @ g + L2 * W2,
                    g.sum(0)
                ]
            else:
                grads = [
                    x.T @ g + L2 * W1,
                    g.sum(0)
                ]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v_ = state[i]
                m *= 0.9; m += 0.1 * gr
                v_ *= 0.999; v_ += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v_ / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        if verbose and ep % 10 == 0:
            pred = np.argmax(logits, axis=1)
            acc = (pred == yy).mean()
            print(f"epoch {ep}, batch acc {acc:.4f}")
    return params

def eval_mlp(X, y, params, H):
    if H > 0:
        W1, b1, W2, b2 = params
        a = X @ W1 + b1
        h = np.maximum(a, 0)
        logits = h @ W2 + b2
    else:
        W1, b1 = params
        logits = X @ W1 + b1
    pred = np.argmax(logits, axis=1)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    # split: last 20% for validation
    val_size = n // 5
    train_idx = np.arange(n - val_size)
    val_idx = np.arange(n - val_size, n)
    X_train_bytes, y_train = X_bytes[train_idx], y[train_idx]
    X_val_bytes, y_val = X_bytes[val_idx], y[val_idx]
    # feature extraction
    v_train = dequantize(X_train_bytes)
    v_val = dequantize(X_val_bytes)
    feats_train = extract_features(v_train)
    feats_val = extract_features(v_val)
    # normalize on train
    feats_train_n, mean_feat, std_feat = normalize(feats_train)
    feats_val_n, _, _ = normalize(feats_val, mean_feat, std_feat)
    # hyperparameter search
    best_acc = -1
    best_params = None
    best_H = None
    rng_base = np.random.default_rng(SEED)
    for H in GRID['H']:
        for lr in GRID['lr']:
            for L2 in GRID['L2']:
                rng = np.random.default_rng(SEED)  # reset for each config
                params = train_mlp(feats_train_n, y_train, H, lr, L2, EPOCHS_SEARCH, rng)
                acc = eval_mlp(feats_val_n, y_val, params, H)
                if acc > best_acc:
                    best_acc = acc
                    best_params = params
                    best_H = H
    print(f"Best validation accuracy: {best_acc:.4f} with H={best_H}")
    # retrain on all data
    v_all = dequantize(X_bytes)
    feats_all = extract_features(v_all)
    feats_all_n, mean_feat_all, std_feat_all = normalize(feats_all)
    rng = np.random.default_rng(SEED)
    final_params = train_mlp(feats_all_n, y, best_H, GRID['lr'][0], GRID['L2'][0], EPOCHS_FULL, rng, verbose=True)
    # save weights
    F = 11
    C = 2
    H = best_H
    magic = 0x414E4F4D  # 'ANOM'
    out = struct.pack("<4i", magic, F, H, C)
    out += mean_feat_all.astype("<f4").tobytes()
    out += std_feat_all.astype("<f4").tobytes()
    if H > 0:
        W1, b1, W2, b2 = final_params
        out += W1.astype("<f4").tobytes()
        out += b1.astype("<f4").tobytes()
        out += W2.astype("<f4").tobytes()
        out += b2.astype("<f4").tobytes()
    else:
        W1, b1 = final_params
        out += W1.astype("<f4").tobytes()
        out += b1.astype("<f4").tobytes()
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
    unsigned char *w = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)w;
    if (nw < 16 || hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (F != 11 || C != 2 || H < 0 || H > 128) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * F * 2; // mean, std
    if (H > 0) expected += 4L * (F * H + H + H * C + C);
    else expected += 4L * (F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    const float *mean_feat = (const float *)(w + 16);
    const float *std_feat = mean_feat + F;
    const float *W1 = std_feat + F;
    const float *b1 = W1 + (H ? F * H : F * C);
    const float *W2 = H ? b1 + H : NULL;
    const float *b2 = H ? W2 + H * C : NULL;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[11], feat_n[11];
    float *hidden = H ? malloc(H * sizeof(float)) : NULL;
    float logits[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        // dequantize to float
        float v[64];
        for (int j = 0; j < 64; j++) v[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;
        // feature extraction
        float sum = 0.0f;
        for (int j = 0; j < 64; j++) sum += v[j];
        feat[0] = sum / 64.0f; // mean
        float var = 0.0f;
        for (int j = 0; j < 64; j++) { float d = v[j] - feat[0]; var += d * d; }
        feat[1] = sqrtf(var / 64.0f); // std
        float vmax = v[0], vmin = v[0];
        for (int j = 1; j < 64; j++) { if (v[j] > vmax) vmax = v[j]; if (v[j] < vmin) vmin = v[j]; }
        feat[2] = vmax;
        feat[3] = vmin;
        feat[4] = vmax - vmin;
        float sum_abs_diff = 0.0f, max_abs_diff = 0.0f, sum_sq_diff = 0.0f, cov = 0.0f;
        int cnt_high = 0, cnt_low = 0;
        for (int j = 0; j < 63; j++) {
            float diff = v[j+1] - v[j];
            float ad = fabsf(diff);
            sum_abs_diff += ad;
            if (ad > max_abs_diff) max_abs_diff = ad;
            sum_sq_diff += diff * diff;
            cov += (v[j] - feat[0]) * (v[j+1] - feat[0]);
        }
        for (int j = 0; j < 64; j++) {
            if (v[j] > 3.5f) cnt_high++;
            if (v[j] < -3.5f) cnt_low++;
        }
        feat[5] = sum_abs_diff / 63.0f;
        feat[6] = max_abs_diff;
        feat[7] = (float)cnt_high;
        feat[8] = (float)cnt_low;
        feat[9] = sum_sq_diff / 63.0f;
        feat[10] = cov / 63.0f;
        // normalize
        for (int f = 0; f < F; f++) {
            feat_n[f] = (feat[f] - mean_feat[f]) / std_feat[f];
        }
        // forward
        if (H > 0) {
            for (int h = 0; h < H; h++) {
                float acc = b1[h];
                for (int f = 0; f < F; f++) acc += feat_n[f] * W1[f * H + h];
                hidden[h] = acc > 0.0f ? acc : 0.0f;
            }
            for (int c = 0; c < C; c++) {
                float acc = b2[c];
                for (int h = 0; h < H; h++) acc += hidden[h] * W2[h * C + c];
                logits[c] = acc;
            }
        } else {
            for (int c = 0; c < C; c++) {
                float acc = b1[c];
                for (int f = 0; f < F; f++) acc += feat_n[f] * W1[f * C + c];
                logits[c] = acc;
            }
        }
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```