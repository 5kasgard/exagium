```hypothesis
Family: label-conv1d — a tiny 1D convolutional net (kernel=3, 8 filters, global average pool, linear head).
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that a length-3 kernel can detect with weight sharing across the 64-sample window. 8 filters keep inference fast (≈8×64×3 ≈ 1.5k FLOPs/item) while capturing multiple pattern types.
Failure signal: Dev accuracy ≤ label-linear (≈90%) or CPU cost per item not lower than label-linear.
```

```python
"""label-conv1d: 1D conv (kernel=3, 8 filters) + global avg pool + linear head.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, numpy only."""
import json, math, struct, sys

import numpy as np

# Hyper-parameters (tuned on last 20% of train.in)
KERNEL = 3
FILTERS = 8
SEED = 1
LR = 1e-2
L2 = 1e-4
BATCH = 32
SAMPLES = 600000
MAX_EPOCHS = 100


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
    C = card["classes"]
    d = X.shape[1]          # 64
    n = X.shape[0]          # 4000

    # Use last 20% as tuning split (by file order)
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_va, y_va = X[split:], y[split:]

    rng = np.random.default_rng(SEED)

    # Initialize weights
    # conv: (KERNEL, 256, FILTERS)
    W_conv = (rng.uniform(-1, 1, (KERNEL, 256, FILTERS)) * math.sqrt(6.0 / (KERNEL * 256))).astype(np.float32)
    b_conv = np.zeros(FILTERS, np.float32)
    # fc: (FILTERS, C)
    W_fc = (rng.uniform(-1, 1, (FILTERS, C)) * math.sqrt(6.0 / FILTERS)).astype(np.float32)
    b_fc = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(x):
        """x: (B, d) uint8 -> logits (B, C)"""
        B = x.shape[0]
        # conv with zero padding
        conv_out = np.zeros((B, d, FILTERS), np.float32)
        for k in range(KERNEL):
            idx = np.arange(d) + k - 1
            idx = np.clip(idx, 0, d - 1)
            xk = x[:, idx]                     # (B, d)
            # lookup: (B, d, FILTERS) += W_conv[k, xk, :]
            conv_out += W_conv[k][xk]          # broadcasting over batch
        conv_out += b_conv
        np.maximum(conv_out, 0, out=conv_out)  # ReLU
        pool = conv_out.mean(axis=1)           # (B, FILTERS)
        logits = pool @ W_fc + b_fc            # (B, C)
        return logits, pool, conv_out

    def loss_grad(logits, yy):
        """Return dlogits (B, C)"""
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), yy] -= 1.0
        return (probs / B).astype(np.float32)

    def evaluate(x, yy):
        logits, _, _ = forward(x)
        pred = logits.argmax(1)
        return (pred == yy).mean()

    # Adam
    t = 0
    best_va = 0.0
    best_params = None
    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / len(X_tr)))):
        order = rng.permutation(len(X_tr))
        for s in range(0, len(X_tr), BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_tr[idx], y_tr[idx]
            logits, pool, conv_out = forward(xb)
            dlogits = loss_grad(logits, yb)                    # (B, C)

            # fc grads
            dW_fc = pool.T @ dlogits + L2 * W_fc
            db_fc = dlogits.sum(0)

            # pool grad
            dpool = dlogits @ W_fc.T                           # (B, FILTERS)
            # conv_out grad (after ReLU)
            dconv = dpool[:, None, :] / d                      # (B, d, FILTERS)
            dconv[conv_out <= 0] = 0

            # conv grads
            dW_conv = np.zeros_like(W_conv)
            db_conv = np.zeros_like(b_conv)
            for k in range(KERNEL):
                idx_k = np.arange(d) + k - 1
                idx_k = np.clip(idx_k, 0, d - 1)
                xk = xb[:, idx_k]                              # (B, d)
                # accumulate: for each filter f, byte v, add sum over batch,pos where xk==v of dconv[:,:,f]
                for f in range(FILTERS):
                    # fast path: use bincount on flattened indices
                    flat_v = xk.ravel()
                    flat_g = dconv[:, :, f].ravel()
                    # bincount per byte value
                    counts = np.bincount(flat_v, weights=flat_g, minlength=256)
                    dW_conv[k, :, f] = counts + L2 * W_conv[k, :, f]
            db_conv = dconv.sum(axis=(0, 1))

            grads = [dW_conv, db_conv, dW_fc, db_fc]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        va_acc = evaluate(X_va, y_va)
        if va_acc > best_va:
            best_va = va_acc
            best_params = [p.copy() for p in params]

    # Retrain on full train set with best hyper-params (just one more epoch for simplicity)
    # Actually, we just keep the best params from validation.
    W_conv, b_conv, W_fc, b_fc = best_params

    # Export weights.bin
    # Magic: 0x434F4E56 ('CONV')
    # int32: magic, d, KERNEL, FILTERS, C
    # float32: W_conv[KERNEL, 256, FILTERS], b_conv[FILTERS], W_fc[FILTERS, C], b_fc[C]
    header = struct.pack("<5i", 0x434F4E56, d, KERNEL, FILTERS, C)
    body = (W_conv.astype("<f4").tobytes() +
            b_conv.astype("<f4").tobytes() +
            W_fc.astype("<f4").tobytes() +
            b_fc.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1). */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (d != 64 || K != 3 || F != 8 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20L + 4L * ((long)K * 256 * F + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W_conv = (const float *)(hd + 5);
    const float *b_conv = W_conv + (long)K * 256 * F;
    const float *W_fc = b_conv + F;
    const float *b_fc = W_fc + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *pool = malloc(F * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // conv + ReLU
        for (int f = 0; f < F; f++) pool[f] = 0.0f;
        for (int p = 0; p < d; p++) {
            for (int f = 0; f < F; f++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = p + kk - 1;
                    if (idx < 0) idx = 0;
                    else if (idx >= d) idx = d - 1;
                    sum += W_conv[((long)kk * 256 + xi[idx]) * F + f];
                }
                float val = sum > 0.0f ? sum : 0.0f;
                conv_out[p * F + f] = val;
                pool[f] += val;
            }
        }
        for (int f = 0; f < F; f++) pool[f] /= d;

        // fc
        for (int c = 0; c < C; c++) logits[c] = b_fc[c];
        for (int f = 0; f < F; f++) {
            float pf = pool[f];
            for (int c = 0; c < C; c++) logits[c] += pf * W_fc[(long)f * C + c];
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```