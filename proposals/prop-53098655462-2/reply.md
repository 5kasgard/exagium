```hypothesis
Family: anocnn – a tiny 1D CNN (8 filters, kernel 5, global max-pool, linear head) on per-position z-scored bytes.
Why: anomalies are short spikes, level shifts, and frequency changes; a small CNN learns matched filters for each, while global max-pooling gives translation invariance. Only ~200 parameters, so it trains in seconds and infers in ~3k instructions.
Failure signal: dev accuracy < 0.97 (CNN capacity too low for this task).
```

```python
"""anocnn: tiny 1D CNN for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: per-position z-score -> Conv1D(8 filters, k=5, pad=2) -> ReLU -> GlobalMaxPool -> Linear(2).
Adam lr=3e-3, L2=1e-4, batch=64, epochs up to 50 with early stopping on last 20% of train.in."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, MAX_EPOCHS = 3e-3, 1e-4, 64, 50
N_FILTERS, KERNEL_SIZE = 8, 5
PAD = KERNEL_SIZE // 2  # 2
MAGIC = 0x414E4F43  # 'ANOC'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]  # 64
    C = card["classes"]         # 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Split: first 80% train, last 20% validation (tuning split)
    split = int(0.8 * n)
    idx = np.arange(n)
    tr_idx, val_idx = idx[:split], idx[split:]

    # Per-position z-score statistics on TRAIN ONLY
    X_tr = X[tr_idx].astype(np.float64)
    mu = X_tr.mean(axis=0)
    sd = X_tr.std(axis=0)
    sd[sd == 0] = 1.0

    def normalize(X_raw):
        return ((X_raw.astype(np.float64) - mu) / sd).astype(np.float32)

    X_tr_n = normalize(X[tr_idx])
    y_tr = y[tr_idx]
    X_val_n = normalize(X[val_idx])
    y_val = y[val_idx]

    rng = np.random.default_rng(SEED)

    # Initialize weights
    # conv: (N_FILTERS, KERNEL_SIZE)
    scale = math.sqrt(6.0 / KERNEL_SIZE)
    W_conv = (rng.uniform(-1, 1, (N_FILTERS, KERNEL_SIZE)) * scale).astype(np.float32)
    b_conv = np.zeros(N_FILTERS, np.float32)
    # fc: (N_FILTERS, C)
    scale2 = math.sqrt(6.0 / N_FILTERS)
    W_fc = (rng.uniform(-1, 1, (N_FILTERS, C)) * scale2).astype(np.float32)
    b_fc = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(Xb):
        # Xb: (B, d)
        B = Xb.shape[0]
        # Conv1D with padding
        # output: (B, d, N_FILTERS)
        out = np.zeros((B, d, N_FILTERS), np.float32)
        for f in range(N_FILTERS):
            w = W_conv[f]
            for i in range(d):
                s = 0.0
                for k in range(KERNEL_SIZE):
                    idx = i - PAD + k
                    if 0 <= idx < d:
                        s += Xb[:, idx] * w[k]
                out[:, i, f] = s + b_conv[f]
        # ReLU
        np.maximum(out, 0, out=out)
        # Global max pool over time
        pooled = out.max(axis=1)  # (B, N_FILTERS)
        # Linear
        logits = pooled @ W_fc + b_fc  # (B, C)
        return logits, pooled, out

    def loss_grad(logits, yb):
        # logits (B, C), yb (B,)
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), yb] -= 1.0
        grad_logits = probs / B  # (B, C)
        loss = -np.log(np.maximum(probs[np.arange(B), yb] + 1.0, 1e-12)).mean()
        return loss, grad_logits

    def backward(Xb, pooled, out_conv, grad_logits):
        # grad_logits (B, C)
        B = Xb.shape[0]
        # FC gradients
        grad_W_fc = pooled.T @ grad_logits + L2 * W_fc
        grad_b_fc = grad_logits.sum(axis=0)
        # Backprop to pooled
        grad_pooled = grad_logits @ W_fc.T  # (B, N_FILTERS)
        # Backprop through max pool: route gradient to max positions
        grad_out = np.zeros_like(out_conv)
        for f in range(N_FILTERS):
            max_pos = out_conv[:, :, f].argmax(axis=1)  # (B,)
            grad_out[np.arange(B), max_pos, f] = grad_pooled[:, f]
        # Backprop through ReLU
        grad_out[out_conv == 0] = 0
        # Backprop through conv
        grad_W_conv = np.zeros_like(W_conv)
        grad_b_conv = np.zeros_like(b_conv)
        for f in range(N_FILTERS):
            g = grad_out[:, :, f]  # (B, d)
            grad_b_conv[f] = g.sum()
            for k in range(KERNEL_SIZE):
                # input index: i - PAD + k
                # we need Xb[:, i - PAD + k] * g[:, i] summed over i and batch
                # vectorized:
                idx = np.arange(d) - PAD + k
                mask = (idx >= 0) & (idx < d)
                valid_i = np.where(mask)[0]
                valid_idx = idx[mask]
                grad_W_conv[f, k] = (Xb[:, valid_idx] * g[:, valid_i]).sum() + L2 * W_conv[f, k]
        # Note: we don't need grad_X for anything
        return [grad_W_conv, grad_b_conv, grad_W_fc, grad_b_fc]

    best_val_acc = -1.0
    best_params = None
    best_epoch = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        order = rng.permutation(len(tr_idx))
        for s in range(0, len(tr_idx), BATCH):
            batch_idx = order[s:s + BATCH]
            Xb = X_tr_n[batch_idx]
            yb = y_tr[batch_idx]
            logits, pooled, out_conv = forward(Xb)
            loss, grad_logits = loss_grad(logits, yb)
            grads = backward(Xb, pooled, out_conv, grad_logits)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # Validation
        logits_val, _, _ = forward(X_val_n)
        pred_val = logits_val.argmax(axis=1)
        val_acc = (pred_val == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_params = [p.copy() for p in params]

    # Retrain on all data for best_epoch
    X_all_n = normalize(X)
    y_all = y
    # Re-initialize
    W_conv = (rng.uniform(-1, 1, (N_FILTERS, KERNEL_SIZE)) * scale).astype(np.float32)
    b_conv = np.zeros(N_FILTERS, np.float32)
    W_fc = (rng.uniform(-1, 1, (N_FILTERS, C)) * scale2).astype(np.float32)
    b_fc = np.zeros(C, np.float32)
    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for epoch in range(best_epoch):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            batch_idx = order[s:s + BATCH]
            Xb = X_all_n[batch_idx]
            yb = y_all[batch_idx]
            logits, pooled, out_conv = forward(Xb)
            loss, grad_logits = loss_grad(logits, yb)
            grads = backward(Xb, pooled, out_conv, grad_logits)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights
    W_conv, b_conv, W_fc, b_fc = params
    # Header: magic, d, N_FILTERS, KERNEL_SIZE, C
    header = struct.pack("<5i", MAGIC, d, N_FILTERS, KERNEL_SIZE, C)
    # Mean, std (d each)
    body = header
    body += mu.astype("<f4").tobytes()
    body += sd.astype("<f4").tobytes()
    # Conv weights (N_FILTERS * KERNEL_SIZE), bias (N_FILTERS)
    body += W_conv.astype("<f4").tobytes()
    body += b_conv.astype("<f4").tobytes()
    # FC weights (N_FILTERS * C), bias (C)
    body += W_fc.astype("<f4").tobytes()
    body += b_fc.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(body)

if __name__ == "__main__":
    main()
```

```c
/* anocnn inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1). */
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hdr = (int32_t *)wbuf;
    if (nw < 20 || hdr[0] != 0x414E4F43) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hdr[1], nf = hdr[2], ks = hdr[3], C = hdr[4];
    int pad = ks / 2;
    if (d != 64 || nf != 8 || ks != 5 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 20 + 4L * (2L * d + nf * ks + nf + nf * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expect %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(hdr + 5);
    const float *sd = mu + d;
    const float *W_conv = sd + d;
    const float *b_conv = W_conv + nf * ks;
    const float *W_fc = b_conv + nf;
    const float *b_fc = W_fc + nf * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float xnorm[64];
    float conv_out[64][8];
    float pooled[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            xnorm[j] = (xi[j] - mu[j]) / sd[j];
        }

        // Conv1D + ReLU
        for (int f = 0; f < nf; f++) {
            const float *w = W_conv + f * ks;
            float bias = b_conv[f];
            for (int t = 0; t < d; t++) {
                float sum = bias;
                for (int kk = 0; kk < ks; kk++) {
                    int idx = t - pad + kk;
                    if (idx >= 0 && idx < d) {
                        sum += xnorm[idx] * w[kk];
                    }
                }
                conv_out[t][f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global max pool
        for (int f = 0; f < nf; f++) {
            float mx = conv_out[0][f];
            for (int t = 1; t < d; t++) if (conv_out[t][f] > mx) mx = conv_out[t][f];
            pooled[f] = mx;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int f = 0; f < nf; f++) sum += pooled[f] * W_fc[f * C + c];
            logits[c] = sum;
        }

        unsigned char best = 0;
        if (logits[1] > logits[0]) best = 1;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```