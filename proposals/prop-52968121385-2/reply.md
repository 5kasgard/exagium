```hypothesis
Family "anomlp": 12 handcrafted time-series features (mean, std, min, max, mean/max abs diff, spike count, autocorr lags 1–5) fed to a 1-hidden-layer MLP (16 ReLU units). These features directly target the three anomaly types (spike, level shift, frequency change) and are extremely cheap to compute. The tiny MLP adds nonlinear interactions. Expect dev accuracy ≥ 0.98 at < 5k instructions/item. If accuracy < 0.97, the feature set is insufficient for this task.
```
```python
import json, math, struct, sys
import numpy as np

H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
VAL_FRACTION = 0.2

MAGIC = 0x414E4F4D  # 'ANOM' in little-endian ASCII
NFEAT = 12

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X_bytes):
    """X_bytes: (n, 64) uint8 -> (n, NFEAT) float32"""
    n = X_bytes.shape[0]
    feats = np.zeros((n, NFEAT), dtype=np.float32)
    for i in range(n):
        f = X_bytes[i].astype(np.float32)
        mean = f.mean()
        std = f.std() + 1e-8
        diff = np.diff(f)
        abs_diff = np.abs(diff)
        acf = []
        for lag in range(1, 6):
            if lag < 64:
                corr = np.corrcoef(f[:-lag], f[lag:])[0, 1]
                if np.isnan(corr):
                    corr = 0.0
            else:
                corr = 0.0
            acf.append(corr)
        feats[i] = np.array([
            mean, std, f.max(), f.min(),
            abs_diff.mean(), abs_diff.max(),
            np.sum(f > mean + 2 * std),
            *acf
        ], dtype=np.float32)
    return feats

def softmax_cross_entropy_grad(logits, y):
    """logits: (B, C), y: (B,) int -> gradient (B, C)"""
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits, dtype=np.float32)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return (probs / len(y)).astype(np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]

    # Feature extraction
    X_feat = extract_features(X_bytes)

    # Split train/val (last 20% for validation)
    val_size = int(n * VAL_FRACTION)
    train_idx = np.arange(n - val_size)
    val_idx = np.arange(n - val_size, n)

    # Normalize features using training portion
    feat_mean = X_feat[train_idx].mean(axis=0)
    feat_std = X_feat[train_idx].std(axis=0) + 1e-8
    X_norm = (X_feat - feat_mean) / feat_std

    # Validation set for early stopping
    X_val = X_norm[val_idx]
    y_val = y[val_idx]

    # Train on training portion with early stopping
    rng = np.random.default_rng(SEED)
    k = NFEAT
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    best_val_acc = -1.0
    best_epoch = 0
    best_params = None
    t = 0

    n_train = len(train_idx)
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_train))

    for epoch in range(epochs):
        order = rng.permutation(n_train)
        for s in range(0, n_train, BATCH):
            idx = train_idx[order[s:s+BATCH]]
            z, yy = X_norm[idx], y[idx]
            # forward
            h = z @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2
            # backward
            g = softmax_cross_entropy_grad(logits, yy)
            gh = (g @ W2.T) * (h > 0)
            grads = [
                z.T @ gh + L2 * W1,
                gh.sum(0),
                h_relu.T @ g + L2 * W2,
                g.sum(0)
            ]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)

        # validation accuracy
        h_val = X_val @ W1 + b1
        h_val_relu = np.maximum(h_val, 0)
        logits_val = h_val_relu @ W2 + b2
        pred_val = logits_val.argmax(axis=1)
        val_acc = (pred_val == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_params = [p.copy() for p in params]

    print(f"Best val accuracy: {best_val_acc:.4f} at epoch {best_epoch}", file=sys.stderr)

    # Retrain on full data for best_epoch epochs
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for epoch in range(best_epoch + 1):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z, yy = X_norm[idx], y[idx]
            h = z @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2
            g = softmax_cross_entropy_grad(logits, yy)
            gh = (g @ W2.T) * (h > 0)
            grads = [
                z.T @ gh + L2 * W1,
                gh.sum(0),
                h_relu.T @ g + L2 * W2,
                g.sum(0)
            ]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)

    # Pack weights
    out = struct.pack("<4i", MAGIC, NFEAT, H, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += params[0].astype("<f4").tobytes()  # W1
    out += params[1].astype("<f4").tobytes()  # b1
    out += params[2].astype("<f4").tobytes()  # W2
    out += params[3].astype("<f4").tobytes()  # b2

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

static void extract_features(const unsigned char *x, float *feat, const float *fmean, const float *fstd) {
    float f[64];
    for (int i = 0; i < 64; i++) f[i] = (float)x[i];

    float mean = 0.0f;
    for (int i = 0; i < 64; i++) mean += f[i];
    mean /= 64.0f;

    float var = 0.0f;
    for (int i = 0; i < 64; i++) { float d = f[i] - mean; var += d * d; }
    float std = sqrtf(var / 64.0f) + 1e-8f;

    float max_val = f[0], min_val = f[0];
    for (int i = 1; i < 64; i++) {
        if (f[i] > max_val) max_val = f[i];
        if (f[i] < min_val) min_val = f[i];
    }

    float diff[63], abs_diff[63];
    for (int i = 0; i < 63; i++) {
        diff[i] = f[i+1] - f[i];
        abs_diff[i] = fabsf(diff[i]);
    }
    float mean_abs_diff = 0.0f, max_abs_diff = 0.0f;
    for (int i = 0; i < 63; i++) {
        mean_abs_diff += abs_diff[i];
        if (abs_diff[i] > max_abs_diff) max_abs_diff = abs_diff[i];
    }
    mean_abs_diff /= 63.0f;

    int spike_count = 0;
    float threshold = mean + 2.0f * std;
    for (int i = 0; i < 64; i++) if (f[i] > threshold) spike_count++;

    float acf[5] = {0};
    for (int lag = 1; lag <= 5; lag++) {
        if (lag < 64) {
            float num = 0.0f, den1 = 0.0f, den2 = 0.0f;
            for (int i = 0; i < 64 - lag; i++) {
                float a = f[i] - mean;
                float b = f[i+lag] - mean;
                num += a * b;
                den1 += a * a;
                den2 += b * b;
            }
            if (den1 > 0 && den2 > 0) acf[lag-1] = num / sqrtf(den1 * den2);
        }
    }

    float raw[12] = {mean, std, max_val, min_val, mean_abs_diff, max_abs_diff, (float)spike_count,
                     acf[0], acf[1], acf[2], acf[3], acf[4]};
    for (int i = 0; i < 12; i++) feat[i] = (raw[i] - fmean[i]) / fstd[i];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int nfeat = hd[1], H = hd[2], C = hd[3];
    if (nfeat != 12 || C != 2 || H <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }

    long expected = 16 + 4L * (2 * nfeat + nfeat * H + H + H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *fmean = (const float *)(hd + 4);
    const float *fstd = fmean + nfeat;
    const float *W1 = fstd + nfeat;
    const float *b1 = W1 + nfeat * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * nfeat);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        extract_features(xi, feat, fmean, fstd);

        // hidden layer
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int j = 0; j < nfeat; j++) sum += feat[j] * W1[j * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        // output layer
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[h * C + c];
            logits[c] = sum;
        }
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```