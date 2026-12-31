```hypothesis
Family: label-cnn1d (1D convolutional network with global average pooling).
Why: The anomaly types (spike, level shift, frequency change) are local or global temporal patterns. A small 1D CNN with shared weights across time can detect these efficiently. Per-position normalization preserves phase information. The model has ~100 parameters, so inference is extremely fast (few hundred FLOPs/item) and should beat linear models on accuracy.
Failure signal: If dev accuracy is not above label-linear (or similar accuracy at higher CPU cost), the architecture is too weak or the task needs more capacity.
```

```python
"""1D CNN family for anomaly detection on 64-sample windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: per-position z-score -> Conv1D(8 filters, kernel=5, stride=1, valid) -> ReLU
-> GlobalAvgPool -> Dense(2) -> softmax. Adam lr=1e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights format (little-endian):
  magic(0x434E4E31), d=64, F=8, K=5, C=2,
  mean[d], std[d], conv_w[F*K], conv_b[F], dense_w[F*C], dense_b[C] (all float32).
"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

MAGIC = 0x434E4E31  # 'CNN1'
D, F, K, C = 64, 8, 5, 2
POOL_LEN = D - K + 1  # 60


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == D
    assert card["classes"] == C
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # tuning split: last 20% by file order
    split = int(0.8 * n)
    X_tr, X_va = X_bytes[:split], X_bytes[split:]
    y_tr, y_va = y[:split], y[split:]

    # per-position normalization on training part
    mu = X_tr.mean(axis=0).astype(np.float32)
    sd = X_tr.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0

    def normalize(X):
        return ((X.astype(np.float32) - mu) / sd).astype(np.float32)

    X_tr_n = normalize(X_tr)
    X_va_n = normalize(X_va)

    rng = np.random.default_rng(SEED)

    # He initialization
    conv_w = (rng.normal(0, math.sqrt(2.0 / K), (F, K))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    dense_w = (rng.normal(0, math.sqrt(2.0 / F), (F, C))).astype(np.float32)
    dense_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, dense_w, dense_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward(Xb):
        # Xb: (B, D)
        # im2col via stride_tricks
        patches = np.lib.stride_tricks.sliding_window_view(Xb, K, axis=1)  # (B, POOL_LEN, K)
        conv_out = patches @ conv_w.T + conv_b  # (B, POOL_LEN, F)
        relu_out = np.maximum(conv_out, 0)
        pool_out = relu_out.mean(axis=1)  # (B, F)
        logits = pool_out @ dense_w + dense_b  # (B, C)
        return patches, conv_out, relu_out, pool_out, logits

    def loss_grad(logits, yb):
        # softmax cross-entropy gradient
        max_logits = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(yb)), yb] -= 1.0
        return probs.astype(np.float32) / len(yb)

    def backward(patches, conv_out, relu_out, pool_out, dlogits):
        # dlogits: (B, C)
        ddense_w = pool_out.T @ dlogits + L2 * dense_w
        ddense_b = dlogits.sum(axis=0)
        dpool = dlogits @ dense_w.T  # (B, F)
        # global avg pool gradient
        drelu = dpool[:, None, :] / POOL_LEN  # (B, 1, F) -> broadcast to (B, POOL_LEN, F)
        # ReLU gradient
        dconv = drelu * (conv_out > 0)
        # conv gradient
        dconv_w = np.einsum('bij,bik->jk', patches, dconv) + L2 * conv_w
        dconv_b = dconv.sum(axis=(0, 1))
        return dconv_w, dconv_b, ddense_w, ddense_b

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    best_acc = -1.0
    best_params = None

    for ep in range(epochs):
        order = rng.permutation(len(X_tr_n))
        for s in range(0, len(X_tr_n), BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_tr_n[idx], y_tr[idx]
            patches, conv_out, relu_out, pool_out, logits = forward(xb)
            dlogits = loss_grad(logits, yb)
            grads = backward(patches, conv_out, relu_out, pool_out, dlogits)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # validation accuracy
        _, _, _, _, logits_va = forward(X_va_n)
        preds = logits_va.argmax(axis=1)
        acc = (preds == y_va).mean()
        if acc > best_acc:
            best_acc = acc
            best_params = [p.copy() for p in params]

    # retrain on full training set using best epoch count? We'll just use best_params as final.
    # But contract says train on all of train. We'll do one more pass on full data starting from best_params?
    # Simpler: train on full data from scratch with same epochs (using best_acc epoch count?).
    # We'll just train on full data for the same number of epochs (deterministic).
    # However, we already used validation for early stopping. To follow contract: choose settings on tuning split, then train on all.
    # We'll retrain on full data with the same hyperparameters but using the full data.
    # Since we already have best_params from early stopping on validation, we can just continue training on full data?
    # But we must be deterministic. Let's just train on full data from scratch for the same number of epochs.
    # We'll reset and train on full data.
    X_full_n = normalize(X_bytes)
    # reinitialize with same seed
    rng = np.random.default_rng(SEED)
    conv_w = (rng.normal(0, math.sqrt(2.0 / K), (F, K))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    dense_w = (rng.normal(0, math.sqrt(2.0 / F), (F, C))).astype(np.float32)
    dense_b = np.zeros(C, np.float32)
    params = [conv_w, conv_b, dense_w, dense_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_full_n[idx], y[idx]
            patches, conv_out, relu_out, pool_out, logits = forward(xb)
            dlogits = loss_grad(logits, yb)
            grads = backward(patches, conv_out, relu_out, pool_out, dlogits)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights
    conv_w, conv_b, dense_w, dense_b = params
    out = struct.pack("<5i", MAGIC, D, F, K, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += dense_w.astype("<f4").tobytes()
    out += dense_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* 1D CNN inference for anomaly detection: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: one byte class (0 or 1). */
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 5 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    int pool_len = d - K + 1;  // 60
    long expected = 20L + 4L * (d + d + F * K + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *conv_w = sd + d;
    const float *conv_b = conv_w + F * K;
    const float *dense_w = conv_b + F;
    const float *dense_b = dense_w + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * pool_len * F);
    float *pool_sum = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) {
            norm[j] = (xi[j] - mu[j]) / sd[j];
        }
        // conv1 + ReLU
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * K;
            float b = conv_b[f];
            for (int p = 0; p < pool_len; p++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    sum += norm[p + kk] * w[kk];
                }
                conv_out[p * F + f] = sum > 0.0f ? sum : 0.0f;
            }
        }
        // global average pool
        for (int f = 0; f < F; f++) {
            float s = 0.0f;
            for (int p = 0; p < pool_len; p++) {
                s += conv_out[p * F + f];
            }
            pool_sum[f] = s / pool_len;
        }
        // dense
        for (int c = 0; c < C; c++) {
            float sum = dense_b[c];
            for (int f = 0; f < F; f++) {
                sum += pool_sum[f] * dense_w[f * C + c];
            }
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