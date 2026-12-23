```hypothesis
Family: label-conv1d – a tiny 1D CNN (8 filters, kernel 5) with global max-pooling and a linear head.
Why: anomalies are local (spikes, level shifts) or change local frequency; a small convolutional layer can learn
      shift-invariant detectors for these patterns while the linear baseline cannot.
Failure: dev accuracy does not exceed label-linear, or inference cost (instructions/item) is more than 2× label-linear.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters (tuned on last 20% of train.in)
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
NUM_FILTERS = 8
KERNEL_SIZE = 5
PADDING = KERNEL_SIZE // 2  # 2
C = 2  # binary

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X_bytes.shape
    assert d == 64 and card["classes"] == 2

    rng = np.random.default_rng(SEED)

    # Per-position normalization
    X = X_bytes.astype(np.float32)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X_norm = (X - mean) / std  # (n, 64)

    # Initialize weights (He init)
    fan_in_conv = KERNEL_SIZE
    conv_w = rng.normal(0, np.sqrt(2.0 / fan_in_conv), size=(NUM_FILTERS, KERNEL_SIZE)).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, dtype=np.float32)
    fan_in_lin = NUM_FILTERS
    lin_w = rng.normal(0, np.sqrt(2.0 / fan_in_lin), size=(NUM_FILTERS, C)).astype(np.float32)
    lin_b = np.zeros(C, dtype=np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # Pre-allocate buffers for speed
    x_batch = np.zeros((BATCH, d), np.float32)
    y_batch = np.zeros(BATCH, np.int64)
    conv_out = np.zeros((BATCH, d, NUM_FILTERS), np.float32)
    relu_out = np.zeros((BATCH, d, NUM_FILTERS), np.float32)
    pool_out = np.zeros((BATCH, NUM_FILTERS), np.float32)
    logits = np.zeros((BATCH, C), np.float32)
    probs = np.zeros((BATCH, C), np.float32)
    dlogits = np.zeros((BATCH, C), np.float32)
    dpool = np.zeros((BATCH, NUM_FILTERS), np.float32)
    drelu = np.zeros((BATCH, d, NUM_FILTERS), np.float32)
    # For max-pool indices
    pool_idx = np.zeros((BATCH, NUM_FILTERS), np.int32)

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            bsz = len(idx)
            x_batch[:bsz] = X_norm[idx]
            y_batch[:bsz] = y[idx]

            # ---- Forward ----
            # Conv1d with zero padding
            conv_out[:bsz] = conv_b  # broadcast bias
            for f in range(NUM_FILTERS):
                wf = conv_w[f]
                for t_pos in range(d):
                    acc = 0.0
                    for k in range(KERNEL_SIZE):
                        idx_in = t_pos + k - PADDING
                        if 0 <= idx_in < d:
                            acc += x_batch[:bsz, idx_in] * wf[k]
                    conv_out[:bsz, t_pos, f] += acc

            # ReLU
            np.maximum(conv_out[:bsz], 0, out=relu_out[:bsz])

            # Global max pool (first max wins)
            pool_idx[:bsz] = np.argmax(relu_out[:bsz], axis=1)
            pool_out[:bsz] = np.take_along_axis(relu_out[:bsz], pool_idx[:bsz, :, None], axis=1).squeeze(1)

            # Linear
            logits[:bsz] = pool_out[:bsz] @ lin_w + lin_b

            # Softmax + cross-entropy gradient
            max_logit = np.max(logits[:bsz], axis=1, keepdims=True)
            exp_logit = np.exp(logits[:bsz] - max_logit)
            probs[:bsz] = exp_logit / np.sum(exp_logit, axis=1, keepdims=True)
            dlogits[:bsz] = probs[:bsz]
            dlogits[np.arange(bsz), y_batch[:bsz]] -= 1.0
            dlogits[:bsz] /= bsz

            # ---- Backward ----
            # Linear
            dlin_w = pool_out[:bsz].T @ dlogits[:bsz] + L2 * lin_w
            dlin_b = dlogits[:bsz].sum(axis=0)
            dpool[:bsz] = dlogits[:bsz] @ lin_w.T

            # Max pool backward (only to the max position)
            drelu[:bsz] = 0
            for i in range(bsz):
                for f in range(NUM_FILTERS):
                    pos = pool_idx[i, f]
                    drelu[i, pos, f] = dpool[i, f]

            # ReLU backward
            drelu[:bsz] *= (conv_out[:bsz] > 0)

            # Conv backward
            dconv_w = np.zeros_like(conv_w)
            dconv_b = np.zeros_like(conv_b)
            for f in range(NUM_FILTERS):
                for k in range(KERNEL_SIZE):
                    idx_in = np.arange(d) + k - PADDING
                    mask = (idx_in >= 0) & (idx_in < d)
                    if np.any(mask):
                        dconv_w[f, k] = np.sum(drelu[:bsz, mask, f] * x_batch[:bsz][:, idx_in[mask]])
                dconv_b[f] = np.sum(drelu[:bsz, :, f])
            dconv_w += L2 * conv_w

            # Adam update
            grads = [dconv_w, dconv_b, dlin_w, dlin_b]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # ---- Export weights ----
    # Magic: 0x434F4E56 ("CONV" little-endian)
    # Format: int32 magic, d, NUM_FILTERS, KERNEL_SIZE, C
    #         float32 mean[d], std[d]
    #         float32 conv_w[NUM_FILTERS][KERNEL_SIZE]
    #         float32 conv_b[NUM_FILTERS]
    #         float32 lin_w[NUM_FILTERS][C]
    #         float32 lin_b[C]
    header = struct.pack("<5i", 0x434F4E56, d, NUM_FILTERS, KERNEL_SIZE, C)
    body = (mean.astype("<f4").tobytes() +
            std.astype("<f4").tobytes() +
            conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            lin_w.astype("<f4").tobytes() +
            lin_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * 1D CNN: 8 filters, kernel 5, zero padding, ReLU, global max pool, linear (2 classes). */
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
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 5 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 20L + (long)d * 4 * 2 + (long)F * K * 4 + (long)F * 4 + (long)F * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *lin_w = conv_b + F;
    const float *lin_b = lin_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float x_norm[64];
    float conv_out[64][8];
    float pool_out[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Conv1d + ReLU
        for (int f = 0; f < F; f++) {
            const float *wf = conv_w + f * K;
            float b = conv_b[f];
            for (int t = 0; t < d; t++) {
                float acc = b;
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - 2;  // PADDING = 2
                    if (idx >= 0 && idx < d) acc += x_norm[idx] * wf[kk];
                }
                conv_out[t][f] = acc > 0 ? acc : 0.0f;
            }
        }

        // Global max pool (first max)
        for (int f = 0; f < F; f++) {
            float maxv = conv_out[0][f];
            for (int t = 1; t < d; t++) if (conv_out[t][f] > maxv) maxv = conv_out[t][f];
            pool_out[f] = maxv;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float acc = lin_b[c];
            for (int f = 0; f < F; f++) acc += pool_out[f] * lin_w[f * C + c];
            logits[c] = acc;
        }

        // Argmax (first max wins)
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```