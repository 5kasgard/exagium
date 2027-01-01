```hypothesis
Family: label-cnn1d — a tiny 1D CNN with 8 filters (kernel 5), ReLU, global average pooling, and a linear head.
Why it should win: Anomalies (spike, level shift, frequency change) are local temporal patterns; a convolutional layer can detect them better than independent per-byte weights. Global average pooling aggregates evidence across the 64-sample window. The model is small (~1k weights) and fast (≈3k multiply-adds per record).
Failure mode: If the 10% anomaly rate causes overfitting on the 4000 training windows, or if the patterns are not local enough for kernel-5 filters, accuracy may not beat label-linear.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Architecture: per-position z-score -> Conv1D(8 filters, kernel=5, pad=2) -> ReLU -> GlobalAvgPool -> Linear(2).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=50 (chosen on last 20% tuning split)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, EPOCHS = 1, 3e-3, 1e-4, 64, 50
F, K, PAD = 8, 5, 2  # filters, kernel, padding (so output length = input length)
MAGIC = 0x434E4E31  # 'CNN1' little-endian


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def normalize(X, mean, std):
    return (X - mean) / std


def conv1d_forward(X, W, b):  # X: (B, L), W: (F, K), b: (F,) -> (B, L, F)
    B, L = X.shape
    Xp = np.pad(X, ((0, 0), (PAD, PAD)), mode='constant')
    out = np.zeros((B, L, F), dtype=np.float32)
    for f in range(F):
        w = W[f]
        for p in range(L):
            out[:, p, f] = b[f] + np.dot(Xp[:, p:p+K], w)
    return out


def conv1d_backward(dY, X, W):  # dY: (B, L, F), X: (B, L), W: (F, K) -> dX (B,L), dW (F,K), db (F,)
    B, L = X.shape
    Xp = np.pad(X, ((0, 0), (PAD, PAD)), mode='constant')
    dX = np.zeros_like(X)
    dW = np.zeros_like(W)
    db = np.zeros(F, dtype=np.float32)
    for f in range(F):
        db[f] = dY[:, :, f].sum()
        for p in range(L):
            xseg = Xp[:, p:p+K]
            dW[f] += np.dot(dY[:, p, f], xseg)
            dX[:, p] += dY[:, p, f] * W[f]
    return dX, dW, db


def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_all.shape[1]
    n = X_all.shape[0]

    # split: first 80% train, last 20% validation (tuning split)
    split = int(0.8 * n)
    idx = np.arange(n)
    X_tr, y_tr = X_all[:split], y_all[:split]
    X_val, y_val = X_all[split:], y_all[split:]

    # normalization stats on training split
    mean = X_tr.mean(axis=0).astype(np.float32)
    std = X_tr.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0

    X_tr_n = normalize(X_tr.astype(np.float32), mean, std)
    X_val_n = normalize(X_val.astype(np.float32), mean, std)

    rng = np.random.default_rng(SEED)
    # init weights
    W = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    b = np.zeros(F, np.float32)
    W2 = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [W, b, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(X):
        h = conv1d_forward(X, W, b)
        h = np.maximum(h, 0)
        h = h.mean(axis=1)  # global average pool
        logits = h @ W2 + b2
        return logits, h

    def loss_grad(logits, y):
        # softmax cross-entropy gradient
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(y)), y] -= 1.0
        return probs.astype(np.float32) / len(y)

    best_val_acc, best_epoch, best_params = -1, 0, None
    t = 0
    for epoch in range(EPOCHS):
        order = rng.permutation(len(X_tr))
        for s in range(0, len(X_tr), BATCH):
            idx_b = order[s:s+BATCH]
            Xb, yb = X_tr_n[idx_b], y_tr[idx_b]
            logits, h = forward(Xb)
            g = loss_grad(logits, yb)

            # backward
            dW2 = h.T @ g + L2 * W2
            db2 = g.sum(axis=0)
            dh = g @ W2.T
            dh[h == 0] = 0  # ReLU gradient
            dh = dh[:, None, :] / Xb.shape[1]  # avg pool gradient
            dX, dW, db = conv1d_backward(dh, Xb, W)
            dW += L2 * W

            grads = [dW, db, dW2, db2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)

        # validation accuracy
        val_logits, _ = forward(X_val_n)
        val_pred = val_logits.argmax(axis=1)
        val_acc = (val_pred == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc, best_epoch = val_acc, epoch + 1
            best_params = [p.copy() for p in params]

    print(f"Best epoch {best_epoch}, val acc {best_val_acc:.4f}", file=sys.stderr)

    # retrain on full data for best_epoch epochs
    X_full_n = normalize(X_all.astype(np.float32), mean, std)
    # reinitialize
    W, b, W2, b2 = [(rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32),
                    np.zeros(F, np.float32),
                    (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32),
                    np.zeros(C, np.float32)]
    params = [W, b, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for epoch in range(best_epoch):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx_b = order[s:s+BATCH]
            Xb, yb = X_full_n[idx_b], y_all[idx_b]
            logits, h = forward(Xb)
            g = loss_grad(logits, yb)
            dW2 = h.T @ g + L2 * W2
            db2 = g.sum(axis=0)
            dh = g @ W2.T
            dh[h == 0] = 0
            dh = dh[:, None, :] / d
            dX, dW, db = conv1d_backward(dh, Xb, W)
            dW += L2 * W
            grads = [dW, db, dW2, db2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)

    # export weights
    out = struct.pack("<5i", MAGIC, d, C, F, K)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += params[0].astype("<f4").tobytes()  # W (F,K)
    out += params[1].astype("<f4").tobytes()  # b (F,)
    out += params[2].astype("<f4").tobytes()  # W2 (F,C)
    out += params[3].astype("<f4").tobytes()  # b2 (C,)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: one byte class (0/1) per record.
 * Weights format: magic(0x434E4E31), d, C, F, K; mean[d], std[d]; conv_w[F][K], conv_b[F]; fc_w[F][C], fc_b[C]. All float32 LE. */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (d != 64 || C != 2 || F != 8 || K != 5) { fprintf(stderr, "unexpected dims\n"); return 3; }
    const int PAD = 2;
    long expected = 20 + (long)d * 2 * 4 + (long)F * K * 4 + (long)F * 4 + (long)F * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *fc_w   = conv_b + F;
    const float *fc_b   = fc_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xnorm = malloc(d * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) xnorm[j] = (xi[j] - mean[j]) / std[j];

        // conv1d with padding=2, kernel=5, stride=1
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * K;
            float b = conv_b[f];
            for (int p = 0; p < d; p++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    int idx = p - PAD + kk;
                    if (idx >= 0 && idx < d) sum += xnorm[idx] * w[kk];
                }
                conv_out[p * F + f] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int p = 0; p < d; p++) sum += conv_out[p * F + f];
            pooled[f] = sum / d;
        }

        // linear layer
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * fc_w[f * C + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```