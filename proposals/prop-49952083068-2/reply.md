```hypothesis
Family: label-cnn1d (tiny 1D CNN with global average pooling).
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that a small convolutional layer can detect with translation invariance, while a per-position linear model cannot. The model has ~50 parameters, so inference is a few hundred FLOPs per item.
Failure: If dev accuracy does not exceed label-linear by ≥0.5 % (absolute), the added complexity is not justified.
```

```python
"""label-cnn1d: tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: global z-score → Conv1D(8 filters, kernel=3, stride=1, valid, ReLU)
→ GlobalAvgPool → Linear(8→2). Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights: magic 0x434E4E31, d, C, F, K; float32 mean, std, conv_w[F][K], conv_b[F], lin_w[F][C], lin_b[C]."""
import json, math, struct, sys

import numpy as np

F = 8          # number of filters
K = 3          # kernel size
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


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
    d = X.shape[1]
    assert d == 64 and C == 2 and card["input"]["bytes"] == 64

    rng = np.random.default_rng(SEED)

    # Global normalization
    Xf = X.astype(np.float32)
    mean = Xf.mean()
    std = Xf.std() or 1.0
    Xn = (Xf - mean) / std   # (n, d)

    # Parameters
    # Conv: He init for ReLU
    conv_w = (rng.normal(0, math.sqrt(2.0 / K), (F, K)).astype(np.float32))
    conv_b = np.zeros(F, np.float32)
    # Linear: Xavier uniform
    lin_w = (rng.uniform(-math.sqrt(6.0 / (F + C)), math.sqrt(6.0 / (F + C)), (F, C)).astype(np.float32))
    lin_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xn.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    pool_len = d - K + 1  # 62

    def softmax_cross_entropy_grad(logits, y_idx):
        # logits: (batch, C)
        max_log = logits.max(axis=1, keepdims=True)
        exp_log = np.exp(logits - max_log)
        probs = exp_log / exp_log.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_idx)), y_idx] -= 1.0
        return probs.astype(np.float32) / len(y_idx)

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]          # (b, d)
            yy = y[idx]

            # Forward
            # Conv: (b, pool_len, F)
            conv_out = np.zeros((len(idx), pool_len, F), np.float32)
            for f in range(F):
                for k in range(K):
                    conv_out[:, :, f] += x[:, k:k+pool_len] * conv_w[f, k]
                conv_out[:, :, f] += conv_b[f]
            relu_out = np.maximum(conv_out, 0.0)
            # Global average pool
            pool_out = relu_out.mean(axis=1)                 # (b, F)
            # Linear
            logits = pool_out @ lin_w + lin_b                # (b, C)

            # Backward
            dlogits = softmax_cross_entropy_grad(logits, yy)      # (b, C)
            # Linear grads
            dlin_w = pool_out.T @ dlogits + L2 * lin_w            # (F, C)
            dlin_b = dlogits.sum(axis=0)                          # (C,)
            # Pool grad
            dpool = dlogits @ lin_w.T                             # (b, F)
            # ReLU grad
            drelu = (dpool[:, None, :] / pool_len) * (conv_out > 0)   # (b, pool_len, F)
            # Conv grads
            dconv_w = np.zeros_like(conv_w)
            dconv_b = np.zeros_like(conv_b)
            for f in range(F):
                for k in range(K):
                    dconv_w[f, k] = (drelu[:, :, f] * x[:, k:k+pool_len]).sum() + L2 * conv_w[f, k]
                dconv_b[f] = drelu[:, :, f].sum()

            grads = [dconv_w, dconv_b, dlin_w, dlin_b]

            # Adam update
            t = 1  # we'll use a global step counter
            # but we need a persistent step counter; we'll manage outside
            # We'll keep a simple step counter
            pass  # placeholder

    # We'll implement Adam with a global step counter
    # Let's restructure the loop with a step counter

    # Re-initialize for clarity
    conv_w = (rng.normal(0, math.sqrt(2.0 / K), (F, K)).astype(np.float32))
    conv_b = np.zeros(F, np.float32)
    lin_w = (rng.uniform(-math.sqrt(6.0 / (F + C)), math.sqrt(6.0 / (F + C)), (F, C)).astype(np.float32))
    lin_b = np.zeros(C, np.float32)
    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    step = 0

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]
            yy = y[idx]
            bsz = len(idx)

            # Forward
            conv_out = np.zeros((bsz, pool_len, F), np.float32)
            for f in range(F):
                for k in range(K):
                    conv_out[:, :, f] += x[:, k:k+pool_len] * conv_w[f, k]
                conv_out[:, :, f] += conv_b[f]
            relu_out = np.maximum(conv_out, 0.0)
            pool_out = relu_out.mean(axis=1)
            logits = pool_out @ lin_w + lin_b

            # Backward
            max_log = logits.max(axis=1, keepdims=True)
            exp_log = np.exp(logits - max_log)
            probs = exp_log / exp_log.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yy] -= 1.0
            dlogits = (probs / bsz).astype(np.float32)

            dlin_w = pool_out.T @ dlogits + L2 * lin_w
            dlin_b = dlogits.sum(axis=0)
            dpool = dlogits @ lin_w.T
            drelu = (dpool[:, None, :] / pool_len) * (conv_out > 0)

            dconv_w = np.zeros_like(conv_w)
            dconv_b = np.zeros_like(conv_b)
            for f in range(F):
                for k in range(K):
                    dconv_w[f, k] = (drelu[:, :, f] * x[:, k:k+pool_len]).sum() + L2 * conv_w[f, k]
                dconv_b[f] = drelu[:, :, f].sum()

            grads = [dconv_w, dconv_b, dlin_w, dlin_b]

            step += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** step)
                v_hat = v / (1 - 0.999 ** step)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<5i", magic, d, C, F, K)
    out += struct.pack("<2f", mean, std)
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += lin_w.astype("<f4").tobytes()
    out += lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1). */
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
    if (nw < 24) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (d != 64 || C != 2 || F != 8 || K != 3) { fprintf(stderr, "unexpected architecture\n"); return 3; }
    int pool_len = d - K + 1;  // 62
    size_t expected = 20 + 2*4 + (size_t)F*K*4 + (size_t)F*4 + (size_t)F*C*4 + (size_t)C*4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 5);
    float mean = ptr[0], std = ptr[1]; ptr += 2;
    const float (*conv_w)[K] = (const float (*)[K])ptr; ptr += F * K;
    const float *conv_b = ptr; ptr += F;
    const float (*lin_w)[C] = (const float (*)[C])ptr; ptr += F * C;
    const float *lin_b = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        float xn[64];
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mean) / std;

        // Conv + ReLU
        float conv_out[62][8];
        for (int p = 0; p < pool_len; p++) {
            for (int f = 0; f < F; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) sum += xn[p + kk] * conv_w[f][kk];
                conv_out[p][f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global average pool
        float pool_out[8] = {0};
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int p = 0; p < pool_len; p++) sum += conv_out[p][f];
            pool_out[f] = sum / pool_len;
        }

        // Linear
        float logits[2] = {lin_b[0], lin_b[1]};
        for (int f = 0; f < F; f++) {
            logits[0] += pool_out[f] * lin_w[f][0];
            logits[1] += pool_out[f] * lin_w[f][1];
        }

        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```