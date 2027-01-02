```hypothesis
Family: label-tinycnn. A tiny 1D CNN (2 filters, kernel 3) with global max pooling and logistic regression captures local temporal anomalies (spikes, frequency shifts) in 64-sample sinusoidal windows. With ~150 parameters and <500 ops/item, it should exceed label-linear accuracy on dev. If dev accuracy <= label-linear, the architecture is insufficient for this task.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 32
EPOCHS = 50
NUM_FILTERS = 2
KERNEL_SIZE = 3
PADDING = KERNEL_SIZE // 2
MAGIC = 0x414E4F4D  # 'ANOM'


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64
    train_recs = records(sys.argv[2])
    key_recs = records(sys.argv[3])
    X = np.frombuffer(b"".join(train_recs), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in key_recs], dtype=np.int64)
    n = X.shape[0]
    assert n == len(y)

    rng = np.random.default_rng(SEED)
    Xf = X.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    inv_std = 1.0 / std
    X_norm = (Xf - mean) * inv_std  # (n, d)

    # Initialize parameters
    W_conv = rng.normal(0, math.sqrt(2.0 / KERNEL_SIZE), (NUM_FILTERS, KERNEL_SIZE)).astype(np.float32)
    b_conv = np.zeros(NUM_FILTERS, np.float32)
    W_logit = rng.normal(0, math.sqrt(2.0 / NUM_FILTERS), (NUM_FILTERS,)).astype(np.float32)
    b_logit = np.float32(0.0)

    params = [W_conv, b_conv, W_logit, b_logit]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(x):
        batch = x.shape[0]
        x_pad = np.pad(x, ((0, 0), (PADDING, PADDING)), mode='constant')
        conv_out = np.zeros((batch, d, NUM_FILTERS), np.float32)
        for f in range(NUM_FILTERS):
            for k in range(KERNEL_SIZE):
                conv_out[:, :, f] += x_pad[:, k:k + d] * W_conv[f, k]
            conv_out[:, :, f] += b_conv[f]
        np.maximum(conv_out, 0, out=conv_out)
        pooled = conv_out.max(axis=1)
        logits = pooled @ W_logit + b_logit
        return logits, pooled, conv_out

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X_norm[idx]
            yb = y[idx].astype(np.float32)
            logits, pooled, conv_out = forward(xb)
            p = 1.0 / (1.0 + np.exp(-logits))
            grad_logits = (p - yb) / len(yb)

            grad_W_logit = pooled.T @ grad_logits + L2 * W_logit
            grad_b_logit = grad_logits.sum()
            grad_pooled = grad_logits[:, None] * W_logit[None, :]

            grad_conv = np.zeros_like(conv_out)
            batch = xb.shape[0]
            for i in range(batch):
                for f in range(NUM_FILTERS):
                    max_pos = np.argmax(conv_out[i, :, f])
                    grad_conv[i, max_pos, f] = grad_pooled[i, f]

            x_pad_batch = np.pad(xb, ((0, 0), (PADDING, PADDING)), mode='constant')
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            for f in range(NUM_FILTERS):
                for k in range(KERNEL_SIZE):
                    grad_W_conv[f, k] = np.sum(x_pad_batch[:, k:k + d] * grad_conv[:, :, f]) + L2 * W_conv[f, k]
                grad_b_conv[f] = np.sum(grad_conv[:, :, f])

            grads = [grad_W_conv, grad_b_conv, grad_W_logit, grad_b_logit]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m = 0.9 * m + 0.1 * gr
                v = 0.999 * v + 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
                state[i] = (m, v)

    # Write weights.bin
    out = struct.pack("<5i", MAGIC, d, NUM_FILTERS, KERNEL_SIZE, 2)
    out += mean.astype("<f4").tobytes()
    out += inv_std.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_logit.astype("<f4").tobytes()
    out += struct.pack("<f", b_logit)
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw != 576) { fprintf(stderr, "bad weights size: %ld != 576\n", nw); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x414E4F4D) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], nf = hd[2], ks = hd[3], nc = hd[4];
    if (d != 64 || nf != 2 || ks != 3 || nc != 2) { fprintf(stderr, "bad header values\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *inv_std = mean + d;
    const float *W_conv = inv_std + d;
    const float *b_conv = W_conv + nf * ks;
    const float *W_logit = b_conv + nf;
    const float b_logit = W_logit[nf];

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float norm[64];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            norm[j] = (xi[j] - mean[j]) * inv_std[j];
        }
        float maxv[2] = {-INFINITY, -INFINITY};
        for (int f = 0; f < nf; f++) {
            for (int t = 0; t < d; t++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < ks; kk++) {
                    int idx = t + kk - 1;
                    if (idx >= 0 && idx < d) sum += norm[idx] * W_conv[f * ks + kk];
                }
                if (sum < 0) sum = 0;
                if (sum > maxv[f]) maxv[f] = sum;
            }
        }
        float logit = b_logit + maxv[0] * W_logit[0] + maxv[1] * W_logit[1];
        unsigned char pred = (logit > 0) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```