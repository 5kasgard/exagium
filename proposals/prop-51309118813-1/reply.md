```hypothesis
Family: label-diff (logistic regression on raw bytes + first differences).
Why: The anomalies are spikes, level shifts, and frequency changes – all produce sharp local changes in the 64-sample window. First differences directly highlight these events, while the raw bytes capture the baseline sinusoid. A linear model on 127 features (64 raw + 63 diffs) adds only ~2x the parameters of label-linear but captures adjacent-byte interactions that per-byte lookup tables miss. Inference remains a single dot product per class.
Failure signal: If dev accuracy does not exceed label-linear (or matches it with higher CPU cost), the added features do not help for this anomaly distribution.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    assert d == 64
    C = card["classes"]
    assert C == 2

    # last 20% for validation (tuning split)
    val_size = n // 5
    train_size = n - val_size
    X_train_raw = X[:train_size]
    y_train = y[:train_size]
    X_val_raw = X[train_size:]
    y_val = y[train_size:]

    def extract_features(X_raw):
        X_float = X_raw.astype(np.float32)
        diff = X_float[:, 1:] - X_float[:, :-1]
        return np.concatenate([X_float, diff], axis=1)  # (n, 127)

    feats_train = extract_features(X_train_raw)
    mean = feats_train.mean(axis=0).astype(np.float32)
    std = feats_train.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0

    def normalize(feats):
        return (feats - mean) / std

    feats_train_n = normalize(feats_train)
    feats_val_n = normalize(extract_features(X_val_raw))

    rng = np.random.default_rng(SEED)
    n_feats = feats_train_n.shape[1]
    W = rng.normal(0, 0.01, size=(C, n_feats)).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)

    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    best_val_acc = 0
    best_epoch = 0
    best_W, best_b = W.copy(), b.copy()

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / train_size))
    for epoch in range(1, max_epochs + 1):
        perm = rng.permutation(train_size)
        for i in range(0, train_size, BATCH):
            idx = perm[i:i+BATCH]
            x = feats_train_n[idx]
            yy = y_train[idx]
            batch_size = len(yy)
            logits = x @ W.T + b
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            dlogits = probs.copy()
            dlogits[np.arange(batch_size), yy] -= 1
            dlogits /= batch_size
            dW = dlogits.T @ x + 2 * L2 * W
            db = dlogits.sum(axis=0)
            t += 1
            for param, grad, m, v in [(W, dW, mW, vW), (b, db, mb, vb)]:
                m *= beta1; m += (1 - beta1) * grad
                v *= beta2; v += (1 - beta2) * grad * grad
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + eps)

        val_logits = feats_val_n @ W.T + b
        val_pred = val_logits.argmax(axis=1)
        val_acc = (val_pred == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_W, best_b = W.copy(), b.copy()

    # retrain on all data with best epoch count
    feats_all = extract_features(X)
    mean_all = feats_all.mean(axis=0).astype(np.float32)
    std_all = feats_all.std(axis=0).astype(np.float32)
    std_all[std_all == 0] = 1.0
    feats_all_n = (feats_all - mean_all) / std_all

    rng = np.random.default_rng(SEED)
    W = rng.normal(0, 0.01, size=(C, n_feats)).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0

    for epoch in range(1, best_epoch + 1):
        perm = rng.permutation(n)
        for i in range(0, n, BATCH):
            idx = perm[i:i+BATCH]
            x = feats_all_n[idx]
            yy = y[idx]
            batch_size = len(yy)
            logits = x @ W.T + b
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            dlogits = probs.copy()
            dlogits[np.arange(batch_size), yy] -= 1
            dlogits /= batch_size
            dW = dlogits.T @ x + 2 * L2 * W
            db = dlogits.sum(axis=0)
            t += 1
            for param, grad, m, v in [(W, dW, mW, vW), (b, db, mb, vb)]:
                m *= beta1; m += (1 - beta1) * grad
                v *= beta2; v += (1 - beta2) * grad * grad
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # write weights.bin: magic, d, n_feats, C, mean[n_feats], std[n_feats], W[C][n_feats], b[C]
    magic = 0x44494646  # 'DIFF'
    out = struct.pack("<4i", magic, d, n_feats, C)
    out += mean_all.astype("<f4").tobytes()
    out += std_all.astype("<f4").tobytes()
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x44494646) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1];
    int n_feats = hd[2];
    int C = hd[3];
    if (d != 64 || n_feats != 127 || C != 2) {
        fprintf(stderr, "unexpected dimensions: d=%d n_feats=%d C=%d\n", d, n_feats, C);
        return 3;
    }
    long expected = 16 + 4L * n_feats * 2 + 4L * C * n_feats + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std = mean + n_feats;
    const float *W = std + n_feats;
    const float *b = W + (long)C * n_feats;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feats = malloc(sizeof(float) * n_feats);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) feats[j] = (float)xi[j];
        for (int j = 0; j < d - 1; j++) feats[d + j] = (float)xi[j + 1] - (float)xi[j];

        for (int f = 0; f < n_feats; f++) feats[f] = (feats[f] - mean[f]) / std[f];

        for (int c = 0; c < C; c++) {
            float sum = b[c];
            const float *w = W + (long)c * n_feats;
            for (int f = 0; f < n_feats; f++) sum += feats[f] * w[f];
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```