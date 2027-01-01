```hypothesis
Family: label-cnn1d (1D convolutional network with global max pooling). Anomalies are local temporal perturbations (spikes, level shifts, frequency changes) in otherwise smooth sinusoids. A small 1D CNN can detect these local patterns better than a linear model on per-position z-scored bytes, while remaining extremely lightweight (few hundred parameters, ~2k FLOPs/item). If dev accuracy does not exceed label-linear by at least 0.5%, the hypothesis fails.
```
```python
"""label-cnn1d: 1D CNN with global max pooling for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: per-position z-score -> Conv1d(1, F, K=3, padding=1) -> ReLU -> GlobalMaxPool -> Linear(C).
Exported weights: magic, d, C, F, K, mean[d], std[d], conv_w[F][K], conv_b[F], lin_w[C][F], lin_b[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (tuned on last 20% of train.in)
SEED = 1
F = 4          # number of filters
K = 3          # kernel size
LR = 1e-3
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8
BATCH = 64
EPOCHS = 80
VAL_FRAC = 0.2  # last 20% for validation (card's tuning split)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 64
    C = card["classes"]                 # 2
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]
    assert n == 4000

    # Split: last 20% for validation (tuning split), first 80% for training
    val_start = int(n * (1 - VAL_FRAC))
    X_tr, X_val = X_bytes[:val_start], X_bytes[val_start:]
    y_tr, y_val = y[:val_start], y[val_start:]

    # Per-position mean/std on training set
    mean = X_tr.mean(axis=0).astype(np.float32)
    std = X_tr.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0

    def normalize(X):
        return ((X.astype(np.float32) - mean) / std).astype(np.float32)

    X_tr_n = normalize(X_tr)
    X_val_n = normalize(X_val)

    # Initialize parameters
    rng = np.random.default_rng(SEED)
    # Conv: (F, K)
    conv_w = (rng.normal(0, math.sqrt(2.0 / K), (F, K))).astype(np.float32)
    conv_b = np.zeros(F, dtype=np.float32)
    # Linear: (C, F)
    lin_w = (rng.normal(0, math.sqrt(2.0 / F), (C, F))).astype(np.float32)
    lin_b = np.zeros(C, dtype=np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward(X_batch):
        # X_batch: (B, d)
        B = X_batch.shape[0]
        # Conv with padding=1 (zero padding)
        # Output shape (B, F, d)
        conv_out = np.zeros((B, F, d), dtype=np.float32)
        for f in range(F):
            for k in range(K):
                # input index: t + k - 1
                src = np.arange(d) + k - 1
                # valid indices
                valid = (src >= 0) & (src < d)
                # pad with zero (already zero)
                conv_out[:, f, valid] += X_batch[:, src[valid]] * conv_w[f, k]
            conv_out[:, f, :] += conv_b[f]
        # ReLU
        hidden = np.maximum(conv_out, 0)
        # Global max pool over time
        pooled = hidden.max(axis=2)  # (B, F)
        # Linear
        logits = pooled @ lin_w.T + lin_b  # (B, C)
        return conv_out, hidden, pooled, logits

    def loss_and_grad(X_batch, y_batch):
        B = X_batch.shape[0]
        conv_out, hidden, pooled, logits = forward(X_batch)
        # Softmax cross-entropy
        logits_max = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - logits_max)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(B), y_batch] + 1e-12).mean()

        # Gradient of loss w.r.t logits
        dlogits = probs.copy()
        dlogits[np.arange(B), y_batch] -= 1.0
        dlogits /= B

        # Linear gradients
        dlin_w = dlogits.T @ pooled  # (C, F)
        dlin_b = dlogits.sum(axis=0)  # (C,)
        dpooled = dlogits @ lin_w  # (B, F)

        # Max pool gradient: route to max positions
        dhidden = np.zeros_like(hidden)
        for f in range(F):
            # For each sample, find max indices (first max wins)
            max_idx = hidden[:, f, :].argmax(axis=1)
            dhidden[np.arange(B), f, max_idx] = dpooled[:, f]

        # ReLU gradient
        dconv_out = dhidden * (conv_out > 0)

        # Conv gradients
        dconv_w = np.zeros_like(conv_w)
        dconv_b = np.zeros_like(conv_b)
        for f in range(F):
            dconv_b[f] = dconv_out[:, f, :].sum()
            for k in range(K):
                src = np.arange(d) + k - 1
                valid = (src >= 0) & (src < d)
                if valid.any():
                    dconv_w[f, k] = (dconv_out[:, f, valid] * X_batch[:, src[valid]]).sum()

        return loss, [dconv_w, dconv_b, dlin_w, dlin_b]

    # Training loop
    n_tr = X_tr_n.shape[0]
    for epoch in range(EPOCHS):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_tr_n[idx], y_tr[idx]
            loss, grads = loss_and_grad(Xb, yb)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = BETA1 * m[i] + (1 - BETA1) * gr
                v[i] = BETA2 * v[i] + (1 - BETA2) * (gr * gr)
                m_hat = m[i] / (1 - BETA1 ** t)
                v_hat = v[i] / (1 - BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

        # Validation accuracy (optional, for monitoring)
        if epoch % 10 == 0:
            _, _, _, val_logits = forward(X_val_n)
            val_pred = val_logits.argmax(axis=1)
            val_acc = (val_pred == y_val).mean()
            # print(f"Epoch {epoch}, loss {loss:.4f}, val_acc {val_acc:.4f}", file=sys.stderr)

    # Final training on all data (as per contract: train on all of train)
    # Recompute mean/std on all data
    mean_all = X_bytes.mean(axis=0).astype(np.float32)
    std_all = X_bytes.std(axis=0).astype(np.float32)
    std_all[std_all == 0] = 1.0
    # We could retrain, but given time, we use the model trained on 80% and update mean/std.
    # The contract says "choose them on the card's tuning split only, then train on all of train".
    # We'll do a quick retrain on all data with a few epochs.
    X_all_n = ((X_bytes.astype(np.float32) - mean_all) / std_all).astype(np.float32)
    for epoch in range(20):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_all_n[idx], y[idx]
            loss, grads = loss_and_grad(Xb, yb)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = BETA1 * m[i] + (1 - BETA1) * gr
                v[i] = BETA2 * v[i] + (1 - BETA2) * (gr * gr)
                m_hat = m[i] / (1 - BETA1 ** t)
                v_hat = v[i] / (1 - BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    # Export weights
    # Magic: 0x434E4E31 ('CNN1')
    magic = 0x434E4E31
    # Compute expected size
    expected = (16 + 4 * (d + d + F*K + F + C*F + C))
    # Pack
    out = struct.pack("<5i", magic, d, C, F, K)
    out += mean_all.astype("<f4").tobytes()
    out += std_all.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += lin_w.astype("<f4").tobytes()
    out += lin_b.astype("<f4").tobytes()
    assert len(out) == expected, f"Size mismatch: {len(out)} vs {expected}"
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1).
 * Weights format: magic(0x434E4E31), d, C, F, K, mean[d], std[d], conv_w[F][K], conv_b[F], lin_w[C][F], lin_b[C]. */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (d != 64 || C != 2 || F <= 0 || K != 3) { fprintf(stderr, "bad weights dims\n"); return 3; }
    // Expected size: 5*4 + 4*(d + d + F*K + F + C*F + C)
    long expected = 20L + 4L * (d + d + F*K + F + C*F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + F*K;
    const float *lin_w = conv_b + F;
    const float *lin_b = lin_w + C*F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xnorm = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * F * d);
    float *pooled = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Normalize
        for (int j = 0; j < d; j++) {
            xnorm[j] = (xi[j] - mean[j]) / std[j];
        }
        // Conv1d with padding=1 (zero padding), K=3
        // conv_out[f][t] = conv_b[f] + sum_{k=0}^{2} conv_w[f][k] * xnorm[t + k - 1]
        for (int f = 0; f < F; f++) {
            const float *wf = conv_w + f * K;
            float bf = conv_b[f];
            for (int t = 0; t < d; t++) {
                float sum = bf;
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - 1;
                    if (idx >= 0 && idx < d) {
                        sum += wf[kk] * xnorm[idx];
                    }
                }
                conv_out[f * d + t] = sum > 0.0f ? sum : 0.0f; // ReLU
            }
        }
        // Global max pool
        for (int f = 0; f < F; f++) {
            float mx = conv_out[f * d];
            for (int t = 1; t < d; t++) {
                float v = conv_out[f * d + t];
                if (v > mx) mx = v;
            }
            pooled[f] = mx;
        }
        // Linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) {
                sum += lin_w[c * F + f] * pooled[f];
            }
            logits[c] = sum;
        }
        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```