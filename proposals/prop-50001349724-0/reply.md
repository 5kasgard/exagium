```hypothesis
Family: label-cnn1d (1D convolutional network with global average pooling).
Why: Anomalies (spikes, level shifts, frequency changes) are local or global temporal patterns; a small 1D CNN can detect them better than a linear model while staying lightweight. The architecture uses 8 filters of kernel size 5, ReLU, global average pooling, and a linear classifier. Per-position input normalization matches the data generation.
Failure signal: If dev accuracy does not exceed label-linear, the anomalies may not be locally separable or the linear model already captures sufficient statistics.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences (anomaly detection).
train.py: deterministic, single-threaded, stdlib+numpy only.
Architecture: input (d=64) -> per-position z-score -> conv1d (F filters, kernel K, ReLU) -> global avg pool -> linear (C=2).
Hyperparameters chosen on last 20% of train.in (tuning split), then retrained on all train.in.
Weights format: magic 0x434E4E31, d, F, K, C; float32 mean[d], std[d], conv_w[F][K], conv_b[F], out_w[F][C], out_b[C]."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters (could be tuned on the tuning split)
F = 8          # number of filters
K = 5          # kernel size
LR = 3e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
PATIENCE = 10
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def normalize(X, mean, std):
    # X: (n, d) uint8 -> float32 normalized
    return ((X.astype(np.float32) - mean) / std).astype(np.float32)

def forward(X, params):
    # X: (n, d) normalized float32
    Wc, bc, Wo, bo = params
    n, d = X.shape
    L = d - K + 1
    # convolution + ReLU
    conv = np.zeros((n, F, L), dtype=np.float32)
    for f in range(F):
        w = Wc[f]  # (K,)
        b = bc[f]
        for p in range(L):
            conv[:, f, p] = np.dot(X[:, p:p+K], w) + b
    np.maximum(conv, 0, out=conv)
    # global average pooling
    pool = conv.mean(axis=2)  # (n, F)
    # linear
    scores = pool @ Wo + bo  # (n, C)
    return scores, conv, pool

def loss_and_grad(X, y, params, conv, pool, scores):
    n = X.shape[0]
    # softmax cross-entropy
    max_s = scores.max(axis=1, keepdims=True)
    exp_s = np.exp(scores - max_s)
    probs = exp_s / exp_s.sum(axis=1, keepdims=True)
    # gradient of loss w.r.t scores
    d_scores = probs.copy()
    d_scores[np.arange(n), y] -= 1.0
    d_scores /= n
    # linear gradients
    Wo, bo = params[2], params[3]
    d_Wo = pool.T @ d_scores + L2 * Wo
    d_bo = d_scores.sum(axis=0)
    d_pool = d_scores @ Wo.T  # (n, F)
    # pooling gradient (average)
    L = conv.shape[2]
    d_conv = d_pool[:, :, np.newaxis] / L  # (n, F, L)
    # ReLU gradient
    d_conv *= (conv > 0)
    # convolution gradients
    Wc, bc = params[0], params[1]
    d_Wc = np.zeros_like(Wc)
    d_bc = np.zeros_like(bc)
    for f in range(F):
        d_bc[f] = d_conv[:, f, :].sum()
        for p in range(L):
            d_Wc[f] += (d_conv[:, f, p][:, np.newaxis] * X[:, p:p+K]).sum(axis=0)
    d_Wc += L2 * Wc
    d_bc /= n
    d_Wc /= n
    d_Wo /= n
    d_bo /= n
    return (d_Wc, d_bc, d_Wo, d_bo), -np.log(probs[np.arange(n), y] + 1e-12).mean()

def accuracy(scores, y):
    return (scores.argmax(axis=1) == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    # load data
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # split: last 20% for tuning
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]
    # normalization stats on train split
    mean = X_train.mean(axis=0).astype(np.float32)
    std = X_train.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    # normalize
    X_train_n = normalize(X_train, mean, std)
    X_val_n = normalize(X_val, mean, std)
    # initialize parameters
    rng = np.random.default_rng(SEED)
    # He initialization for conv weights
    Wc = rng.normal(0, math.sqrt(2.0 / K), size=(F, K)).astype(np.float32)
    bc = np.zeros(F, dtype=np.float32)
    # Xavier for output weights
    Wo = rng.normal(0, math.sqrt(2.0 / F), size=(F, C)).astype(np.float32)
    bo = np.zeros(C, dtype=np.float32)
    params = [Wc, bc, Wo, bo]
    # Adam state
    adam_m = [np.zeros_like(p) for p in params]
    adam_v = [np.zeros_like(p) for p in params]
    t = 0
    best_val_acc = -1.0
    best_epoch = 0
    best_params = None
    # training on train split with validation
    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(split)
        for s in range(0, split, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_train_n[idx], y_train[idx]
            scores, conv, pool = forward(xb, params)
            grads, _ = loss_and_grad(xb, yb, params, conv, pool, scores)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                adam_m[i] = 0.9 * adam_m[i] + 0.1 * g
                adam_v[i] = 0.999 * adam_v[i] + 0.001 * g * g
                m_hat = adam_m[i] / (1 - 0.9 ** t)
                v_hat = adam_v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        # validation
        val_scores, _, _ = forward(X_val_n, params)
        val_acc = accuracy(val_scores, y_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch + 1
            best_params = [p.copy() for p in params]
        elif epoch - best_epoch >= PATIENCE:
            break
    # retrain on full data for best_epoch epochs
    X_full_n = normalize(X, mean, std)
    # reinitialize
    rng = np.random.default_rng(SEED)
    Wc = rng.normal(0, math.sqrt(2.0 / K), size=(F, K)).astype(np.float32)
    bc = np.zeros(F, dtype=np.float32)
    Wo = rng.normal(0, math.sqrt(2.0 / F), size=(F, C)).astype(np.float32)
    bo = np.zeros(C, dtype=np.float32)
    params = [Wc, bc, Wo, bo]
    adam_m = [np.zeros_like(p) for p in params]
    adam_v = [np.zeros_like(p) for p in params]
    t = 0
    for epoch in range(best_epoch):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_full_n[idx], y[idx]
            scores, conv, pool = forward(xb, params)
            grads, _ = loss_and_grad(xb, yb, params, conv, pool, scores)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                adam_m[i] = 0.9 * adam_m[i] + 0.1 * g
                adam_v[i] = 0.999 * adam_v[i] + 0.001 * g * g
                m_hat = adam_m[i] / (1 - 0.9 ** t)
                v_hat = adam_v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    # write weights.bin
    Wc, bc, Wo, bo = params
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5i", magic, d, F, K, C)
    body = (mean.astype("<f4").tobytes() +
            std.astype("<f4").tobytes() +
            Wc.astype("<f4").tobytes() +
            bc.astype("<f4").tobytes() +
            Wo.astype("<f4").tobytes() +
            bo.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output record: 1 byte class (0 or 1).
 * Weights format: magic 0x434E4E31, int32 d, F, K, C; float32 mean[d], std[d],
 * conv_w[F][K], conv_b[F], out_w[F][C], out_b[C]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static unsigned char *slurp(const char *path, long *len) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(3); }
    fseek(f, 0, SEEK_END);
    *len = ftell(f);
    fseek(f, 0, SEEK_SET);
    unsigned char *buf = malloc(*len ? *len : 1);
    if (fread(buf, 1, *len, f) != (size_t)*len) { fprintf(stderr, "short read %s\n", path); exit(3); }
    fclose(f);
    return buf;
}

static const unsigned char *next_rec(const unsigned char *buf, long n, long *pos, uint32_t *out_len) {
    if (*pos + 4 > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    uint32_t k = (uint32_t)buf[*pos] | (uint32_t)buf[*pos+1]<<8 | (uint32_t)buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *out_len = k;
    const unsigned char *rec = buf + *pos + 4;
    *pos += 4 + k;
    return rec;
}

static void put_rec(FILE *f, const unsigned char *rec, uint32_t len) {
    unsigned char hdr[4] = {len & 255, (len>>8)&255, (len>>16)&255, (len>>24)&255};
    fwrite(hdr, 1, 4, f);
    fwrite(rec, 1, len, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long wlen, ilen = 0;
    long N = atol(argv[3]);
    unsigned char *wbuf = slurp(argv[1], &wlen);
    unsigned char *ibuf = N ? slurp(argv[2], &ilen) : NULL;

    // parse header
    if (wlen < 20) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t magic = *(uint32_t*)wbuf;
    if (magic != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int32_t *hdr = (int32_t*)wbuf;
    int d = hdr[1], F = hdr[2], K = hdr[3], C = hdr[4];
    if (d != 64 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    int L = d - K + 1;
    size_t expected = 20
        + (size_t)d * 4 * 2          // mean, std
        + (size_t)F * K * 4          // conv_w
        + (size_t)F * 4              // conv_b
        + (size_t)F * C * 4          // out_w
        + (size_t)C * 4;             // out_b
    if (wlen != (long)expected) { fprintf(stderr, "bad weights size: got %ld expected %zu\n", wlen, expected); return 3; }

    const float *ptr = (const float*)(wbuf + 20);
    const float *mean = ptr; ptr += d;
    const float *std  = ptr; ptr += d;
    const float *conv_w = ptr; ptr += F * K;
    const float *conv_b = ptr; ptr += F;
    const float *out_w  = ptr; ptr += F * C;
    const float *out_b  = ptr;

    float *conv_out = malloc(sizeof(float) * F * L);
    float *pool = malloc(sizeof(float) * F);
    float *scores = malloc(sizeof(float) * C);

    long ipos = 0;
    for (long i = 0; i < N; i++) {
        uint32_t rec_len;
        const unsigned char *rec = next_rec(ibuf, ilen, &ipos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "record %ld length %u != %d\n", i, rec_len, d); return 3; }

        // normalize
        float xnorm[64];
        for (int j = 0; j < d; j++) {
            xnorm[j] = (rec[j] - mean[j]) / std[j];
        }

        // convolution + ReLU
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * K;
            float b = conv_b[f];
            for (int p = 0; p < L; p++) {
                float acc = b;
                for (int k = 0; k < K; k++) acc += xnorm[p + k] * w[k];
                conv_out[f * L + p] = acc > 0 ? acc : 0;
            }
        }

        // global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int p = 0; p < L; p++) sum += conv_out[f * L + p];
            pool[f] = sum / L;
        }

        // linear layer
        for (int c = 0; c < C; c++) {
            float acc = out_b[c];
            for (int f = 0; f < F; f++) acc += pool[f] * out_w[f * C + c];
            scores[c] = acc;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = c;
        put_rec(stdout, &best, 1);
    }

    free(conv_out);
    free(pool);
    free(scores);
    free(wbuf);
    free(ibuf);
    return 0;
}
```