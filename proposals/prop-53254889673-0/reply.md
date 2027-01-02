```hypothesis
Family: label-featmlp (feature-based MLP). Compute 8 handcrafted statistics per 64-sample window (mean, std, max absolute deviation, lag-1 autocorrelation, zero-crossing rate, max absolute difference, min, max) then classify with a tiny 8→16→2 MLP (ReLU hidden). Anomalies are spikes, level shifts, or frequency changes; these statistics directly capture mean shift, outlier magnitude, and periodicity change. The model is extremely fast at inference (≈1k FLOPs) and should beat linear models on accuracy. If dev accuracy is below 0.975 or instructions exceed 5000/item, the feature set is insufficient or the MLP is too large.
```

```python
"""label-featmlp: handcrafted features + small MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters (chosen on tuning split offline)
HIDDEN = 16
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 100
PATIENCE = 10  # early stopping on validation loss

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def bytes_to_float(arr):  # arr: (n, 64) uint8 -> (n, 64) float32 in [-4, 4]
    return (arr.astype(np.float32) / 255.0 * 8.0 - 4.0)

def compute_features(x):  # x: (n, 64) float32
    n = x.shape[0]
    mean = x.mean(axis=1, keepdims=True)               # (n,1)
    centered = x - mean
    std = centered.std(axis=1)                         # (n,)
    max_abs_dev = np.abs(centered).max(axis=1)         # (n,)
    # lag-1 autocorrelation
    num = (centered[:, :-1] * centered[:, 1:]).sum(axis=1)
    den = (centered * centered).sum(axis=1) + 1e-8
    autocorr = num / den                               # (n,)
    # zero-crossing rate
    zc = ((centered[:, :-1] * centered[:, 1:]) < 0).sum(axis=1) / 63.0
    # max absolute first difference
    max_abs_diff = np.abs(x[:, 1:] - x[:, :-1]).max(axis=1)
    min_val = x.min(axis=1)
    max_val = x.max(axis=1)
    feats = np.column_stack([mean[:,0], std, max_abs_dev, autocorr, zc, max_abs_diff, min_val, max_val])
    return feats.astype(np.float32)  # (n, 8)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Split: last 20% for validation (tuning split), first 80% for training
    split = int(0.8 * n)
    idx = np.arange(n)
    train_idx, val_idx = idx[:split], idx[split:]

    X_train_f = bytes_to_float(X_bytes[train_idx])
    X_val_f   = bytes_to_float(X_bytes[val_idx])
    y_train, y_val = y[train_idx], y[val_idx]

    feats_train = compute_features(X_train_f)
    feats_val   = compute_features(X_val_f)

    # Standardize features on training set
    f_mean = feats_train.mean(axis=0)
    f_std  = feats_train.std(axis=0) + 1e-8
    feats_train = (feats_train - f_mean) / f_std
    feats_val   = (feats_val   - f_mean) / f_std

    # MLP: 8 -> HIDDEN (ReLU) -> 2
    rng = np.random.default_rng(SEED)
    k = 8
    W1 = (rng.uniform(-1, 1, (k, HIDDEN)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(HIDDEN, np.float32)
    W2 = (rng.uniform(-1, 1, (HIDDEN, C)) * math.sqrt(6.0 / HIDDEN)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    best_val_loss = float('inf')
    best_params = None
    patience = PATIENCE
    t = 0

    def forward(Z, W1, b1, W2, b2):
        a = Z @ W1 + b1
        h = np.maximum(a, 0)
        logits = h @ W2 + b2
        return logits, h, a

    def loss_and_grad(Z, y, W1, b1, W2, b2):
        logits, h, a = forward(Z, W1, b1, W2, b2)
        # softmax cross-entropy
        logits -= logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        n_batch = Z.shape[0]
        loss = -np.log(probs[np.arange(n_batch), y] + 1e-12).mean()
        # gradient
        dlogits = probs.copy()
        dlogits[np.arange(n_batch), y] -= 1.0
        dlogits /= n_batch
        # grad W2, b2
        gW2 = h.T @ dlogits + L2 * W2
        gb2 = dlogits.sum(axis=0)
        # backprop to hidden
        dh = dlogits @ W2.T
        dh[a <= 0] = 0  # ReLU grad
        gW1 = Z.T @ dh + L2 * W1
        gb1 = dh.sum(axis=0)
        return loss, [gW1, gb1, gW2, gb2]

    for epoch in range(EPOCHS):
        order = rng.permutation(len(train_idx))
        for s in range(0, len(train_idx), BATCH):
            batch_idx = order[s:s+BATCH]
            Z, yy = feats_train[batch_idx], y_train[batch_idx]
            loss, grads = loss_and_grad(Z, yy, W1, b1, W2, b2)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # validation loss
        val_loss, _ = loss_and_grad(feats_val, y_val, W1, b1, W2, b2)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_params = [p.copy() for p in params]
            patience = PATIENCE
        else:
            patience -= 1
            if patience == 0:
                break

    if best_params is not None:
        W1, b1, W2, b2 = best_params

    # Final training on all data (optional, but we already used early stopping on val)
    # We'll just use the best_params.

    # Write weights: magic, num_features, hidden, classes, f_mean, f_std, W1, b1, W2, b2
    magic = 0x464D4C50  # 'FLMP'
    out = struct.pack("<5i", magic, 8, HIDDEN, C, 0)  # last int unused padding for alignment
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-featmlp inference: ./infer weights.bin in.rec N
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
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x464D4C50) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int num_feats = hd[1], H = hd[2], C = hd[3];
    if (num_feats != 8 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20 + (long)num_feats * 4 * 2 + (long)num_feats * H * 4 + H * 4 + (long)H * C * 4 + C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *f_mean = (const float *)(hd + 5);
    const float *f_std  = f_mean + num_feats;
    const float *W1 = f_std + num_feats;
    const float *b1 = W1 + (long)num_feats * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feats[8], hidden[16], logits[2];
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Convert bytes to float in [-4, 4]
        float samples[64];
        for (int j = 0; j < 64; j++) samples[j] = xi[j] / 255.0f * 8.0f - 4.0f;

        // Compute features
        float mean = 0.0f;
        for (int j = 0; j < 64; j++) mean += samples[j];
        mean /= 64.0f;

        float centered[64];
        float var = 0.0f, max_abs_dev = 0.0f;
        for (int j = 0; j < 64; j++) {
            centered[j] = samples[j] - mean;
            var += centered[j] * centered[j];
            float ad = fabsf(centered[j]);
            if (ad > max_abs_dev) max_abs_dev = ad;
        }
        float std = sqrtf(var / 64.0f);

        // autocorr lag 1
        float num = 0.0f;
        for (int j = 0; j < 63; j++) num += centered[j] * centered[j + 1];
        float autocorr = (var > 1e-8f) ? num / var : 0.0f;

        // zero-crossing rate
        int zc = 0;
        for (int j = 0; j < 63; j++) if (centered[j] * centered[j + 1] < 0.0f) zc++;
        float zcr = zc / 63.0f;

        // max absolute first difference
        float max_abs_diff = 0.0f;
        for (int j = 0; j < 63; j++) {
            float d = fabsf(samples[j + 1] - samples[j]);
            if (d > max_abs_diff) max_abs_diff = d;
        }

        float min_val = samples[0], max_val = samples[0];
        for (int j = 1; j < 64; j++) {
            if (samples[j] < min_val) min_val = samples[j];
            if (samples[j] > max_val) max_val = samples[j];
        }

        feats[0] = mean; feats[1] = std; feats[2] = max_abs_dev; feats[3] = autocorr;
        feats[4] = zcr;  feats[5] = max_abs_diff; feats[6] = min_val; feats[7] = max_val;

        // Standardize
        for (int f = 0; f < 8; f++) feats[f] = (feats[f] - f_mean[f]) / f_std[f];

        // Hidden layer: ReLU(feats @ W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int f = 0; f < 8; f++) sum += feats[f] * W1[f * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // Output layer
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[h * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```