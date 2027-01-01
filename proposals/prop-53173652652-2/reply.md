```hypothesis
Family: label-anomconv (tiny 1D CNN with global max-pooling).  
Why: anomalies are local temporal patterns (spike, level shift, frequency change) that a kernel of size 3 can detect via high first/second derivatives; global max-pooling aggregates the strongest anomaly response anywhere in the 64-sample window. A linear model on raw bytes cannot capture these local interactions.  
Failure signal: dev accuracy ≤ label-linear (≈0.96–0.97) or inference cost > 2× label-linear.
```
```python
"""label-anomconv: 1D CNN (8 filters, kernel 3, padding 1) + ReLU + global max-pool + linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only."""
import json, math, struct, sys

import numpy as np

# architecture
FILTERS = 8
KERNEL = 3
PAD = 1
STRIDE = 1
SEED = 1
LR = 1e-2
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 50
PATIENCE = 5

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    C = card["classes"]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # split: last 20% for validation (tuning split)
    split = int(0.8 * n)
    idx = np.arange(n)
    rng.shuffle(idx)
    train_idx, val_idx = idx[:split], idx[split:]

    # per-position z-score on training portion
    mu = X[train_idx].mean(axis=0).astype(np.float32)
    sd = X[train_idx].std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    X_norm = (X.astype(np.float32) - mu) / sd  # (n, 64)

    # model parameters
    fan_in = KERNEL
    scale = math.sqrt(6.0 / fan_in)
    conv_w = (rng.uniform(-1, 1, (FILTERS, KERNEL)) * scale).astype(np.float32)
    conv_b = np.zeros(FILTERS, np.float32)
    linear_w = (rng.uniform(-1, 1, (FILTERS, C)) * math.sqrt(6.0 / FILTERS)).astype(np.float32)
    linear_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, linear_w, linear_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(x):  # x: (B, 64)
        B = x.shape[0]
        # conv1d with padding=1
        x_pad = np.pad(x, ((0,0), (PAD, PAD)), mode='constant')  # (B, 66)
        conv_out = np.zeros((B, FILTERS, d), np.float32)
        for f in range(FILTERS):
            for k in range(KERNEL):
                conv_out[:, f, :] += x_pad[:, k:k+d] * conv_w[f, k]
            conv_out[:, f, :] += conv_b[f]
        np.maximum(conv_out, 0, out=conv_out)  # ReLU
        # global max pool
        pooled = conv_out.max(axis=2)  # (B, FILTERS)
        # linear
        logits = pooled @ linear_w + linear_b
        return logits, pooled, conv_out

    def loss_grad(logits, y_batch):
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), y_batch] -= 1.0
        return probs / B

    best_val_acc = -1.0
    best_params = None
    wait = 0

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(len(train_idx))
        for s in range(0, len(train_idx), BATCH):
            batch_idx = train_idx[order[s:s+BATCH]]
            xb = X_norm[batch_idx]
            yb = y[batch_idx]
            logits, pooled, conv_out = forward(xb)
            g = loss_grad(logits, yb)  # (B, C)

            # linear grads
            grad_linear_w = pooled.T @ g + L2 * linear_w
            grad_linear_b = g.sum(axis=0)

            # backprop through max-pool
            grad_pooled = g @ linear_w.T  # (B, FILTERS)
            # max-pool mask
            max_mask = (conv_out == pooled[:, :, None])  # (B, FILTERS, d)
            # if multiple max, distribute gradient equally
            max_count = max_mask.sum(axis=2, keepdims=True)
            grad_conv_out = np.where(max_mask, grad_pooled[:, :, None] / max_count, 0.0)
            # ReLU mask
            grad_conv_out[conv_out == 0] = 0.0

            # conv grads
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(FILTERS):
                for k in range(KERNEL):
                    grad_conv_w[f, k] = (X_norm[batch_idx][:, k:k+d] * grad_conv_out[:, f, :]).sum() + L2 * conv_w[f, k]
                grad_conv_b[f] = grad_conv_out[:, f, :].sum()

            grads = [grad_conv_w, grad_conv_b, grad_linear_w, grad_linear_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)

        # validation
        val_logits, _, _ = forward(X_norm[val_idx])
        val_pred = val_logits.argmax(axis=1)
        val_acc = (val_pred == y[val_idx]).mean()
        if val_acc > best_val_acc + 1e-4:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break

    # retrain on all data for the same number of epochs as best (or just use best_params)
    # We'll use the best_params found (which are from a checkpoint during training on train split).
    # To be safe, we do one more pass on all data starting from best_params for a few epochs.
    if best_params is not None:
        params = best_params
    # fine-tune on full data for 5 epochs
    for _ in range(5):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            batch_idx = order[s:s+BATCH]
            xb = X_norm[batch_idx]
            yb = y[batch_idx]
            logits, pooled, conv_out = forward(xb)
            g = loss_grad(logits, yb)
            grad_linear_w = pooled.T @ g + L2 * params[2]
            grad_linear_b = g.sum(axis=0)
            grad_pooled = g @ params[2].T
            max_mask = (conv_out == pooled[:, :, None])
            max_count = max_mask.sum(axis=2, keepdims=True)
            grad_conv_out = np.where(max_mask, grad_pooled[:, :, None] / max_count, 0.0)
            grad_conv_out[conv_out == 0] = 0.0
            grad_conv_w = np.zeros_like(params[0])
            grad_conv_b = np.zeros_like(params[1])
            for f in range(FILTERS):
                for k in range(KERNEL):
                    grad_conv_w[f, k] = (X_norm[batch_idx][:, k:k+d] * grad_conv_out[:, f, :]).sum() + L2 * params[0][f, k]
                grad_conv_b[f] = grad_conv_out[:, f, :].sum()
            grads = [grad_conv_w, grad_conv_b, grad_linear_w, grad_linear_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)

    # export weights
    conv_w, conv_b, linear_w, linear_b = params
    # magic: 0x434E4F41 ("ANOC" little-endian)
    magic = 0x434E4F41
    out = struct.pack("<iiiii", magic, d, FILTERS, KERNEL, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += linear_w.astype("<f4").tobytes()
    out += linear_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-anomconv infer.c
 * ./infer weights.bin in.rec N
 * weights format (little-endian):
 *   int32 magic=0x434E4F41, d, F, K, C
 *   float32 mu[d], sd[d]
 *   float32 conv_w[F][K], conv_b[F]
 *   float32 linear_w[F][C], linear_b[C]
 * Each input record: d bytes (d=64). Output: 1 byte class index.
 */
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
    uint32_t k = buf[*pos] | (buf[*pos+1]<<8) | (buf[*pos+2]<<16) | ((uint32_t)buf[*pos+3]<<24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434E4F41) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || K != 3 || F != 8 || C != 2) { fprintf(stderr, "unexpected architecture\n"); return 3; }
    long expected = 20L + 4L*(d + d + F*K + F + F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *conv_w = sd + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *linear_w = conv_b + F;
    const float *linear_b = linear_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * F * d);
    float *pooled = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) norm[j] = (xi[j] - mu[j]) / sd[j];
        // conv1d with padding=1
        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int t = 0; t < d; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - 1;
                    if (idx >= 0 && idx < d) sum += norm[idx] * conv_w[f * K + kk];
                }
                float val = sum > 0 ? sum : 0; // ReLU
                conv_out[f * d + t] = val;
                if (val > maxv) maxv = val;
            }
            pooled[f] = maxv;
        }
        // linear
        for (int c = 0; c < C; c++) {
            float sum = linear_b[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * linear_w[f * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```