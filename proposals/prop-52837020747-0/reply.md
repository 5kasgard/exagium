```hypothesis
Family: label-conv1d (1D convolution + global max pooling + linear head).
Why: Anomalies are local (spike), sustained (level shift), or periodic (frequency change). A small 1D CNN with kernel size 3 captures local patterns weight-shared across the 64 timesteps; global max pooling aggregates the strongest response anywhere in the window. This should outperform per-position linear models on spike/shift detection while staying tiny (16 filters × 3 weights + 16×2 dense). If dev accuracy ≤ label-linear, the family does not justify its extra complexity.
```python
"""label-conv1d: 1D conv (16 filters, kernel 3, pad=1) -> ReLU -> global max pool -> linear.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys
import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
N_FILTERS, KERNEL = 16, 3  # kernel=3, pad=1 -> 64 positions
PAD = KERNEL // 2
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
    d = card["input"]["bytes"]  # 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # per-position z-score (ordinal)
    means = X.mean(axis=0, dtype=np.float64)
    stds = X.std(axis=0, dtype=np.float64)
    stds[stds == 0] = 1.0
    Xn = (X.astype(np.float32) - means.astype(np.float32)) / stds.astype(np.float32)  # (n,64)

    # params
    W_conv = (rng.uniform(-1, 1, (N_FILTERS, KERNEL)).astype(np.float32) *
              math.sqrt(6.0 / KERNEL))
    b_conv = np.zeros(N_FILTERS, np.float32)
    W_fc = (rng.uniform(-1, 1, (N_FILTERS, C)).astype(np.float32) *
            math.sqrt(6.0 / N_FILTERS))
    b_fc = np.zeros(C, np.float32)
    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]          # (B,64)
            yy = y[idx]          # (B,)

            # conv forward
            # pad with zeros (since normalized data has zero mean)
            x_pad = np.pad(x, ((0,0),(PAD,PAD)), mode='constant')  # (B,66)
            conv_out = np.zeros((len(idx), N_FILTERS, d), np.float32)
            for f in range(N_FILTERS):
                for k in range(KERNEL):
                    conv_out[:, f, :] += x_pad[:, k:k+d] * W_conv[f, k]
            conv_out += b_conv.reshape(1, -1, 1)
            relu = np.maximum(conv_out, 0)  # (B,16,64)
            pool = relu.max(axis=2)         # (B,16)

            # fc forward
            logits = pool @ W_fc + b_fc     # (B,2)
            logits -= logits.max(axis=1, keepdims=True)
            probs = np.exp(logits)
            probs /= probs.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = (probs / len(yy)).astype(np.float32)  # (B,2)

            # fc backward
            grad_W_fc = pool.T @ grad_logits + L2 * W_fc
            grad_b_fc = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ W_fc.T  # (B,16)

            # pool backward (max: route gradient to argmax)
            grad_relu = np.zeros_like(relu)
            for b in range(len(idx)):
                for f in range(N_FILTERS):
                    pos = np.argmax(relu[b, f])
                    grad_relu[b, f, pos] = grad_pool[b, f]

            # relu backward
            grad_conv = grad_relu * (conv_out > 0)

            # conv backward
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = grad_conv.sum(axis=(0,2))
            for f in range(N_FILTERS):
                for k in range(KERNEL):
                    grad_W_conv[f, k] = (grad_conv[:, f, :] * x_pad[:, k:k+d]).sum() + L2 * W_conv[f, k]

            grads = [grad_W_conv, grad_b_conv, grad_W_fc, grad_b_fc]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # export: magic, d, N_FILTERS, KERNEL, C; then means[64], stds[64];
    # W_conv[16*3], b_conv[16], W_fc[16*2], b_fc[2]  all float32 little-endian
    magic = 0x434F4E56  # 'CONV'
    hdr = struct.pack("<5i", magic, d, N_FILTERS, KERNEL, C)
    body = (means.astype("<f4").tobytes() + stds.astype("<f4").tobytes() +
            W_conv.astype("<f4").tobytes() + b_conv.astype("<f4").tobytes() +
            W_fc.astype("<f4").tobytes() + b_fc.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(hdr + body)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d infer: ./infer weights.bin in.rec N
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
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wbuf;
    if (hd[0] != 0x434F4E56) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 16 || K != 3 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int PAD = K / 2;
    size_t expected = 20 + (size_t)(d + d + F*K + F + F*C + C) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *means = (const float *)(hd + 5);
    const float *stds  = means + d;
    const float *W_conv = stds + d;
    const float *b_conv = W_conv + (size_t)F * K;
    const float *W_fc = b_conv + F;
    const float *b_fc = W_fc + (size_t)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xnorm = malloc(d * sizeof(float));
    float *conv_out = malloc((size_t)F * d * sizeof(float));
    float *pool_max = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            float v = (float)xi[j];
            float s = stds[j];
            xnorm[j] = s != 0.0f ? (v - means[j]) / s : 0.0f;
        }

        // conv + relu, compute max per filter on the fly
        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int j = 0; j < d; j++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - PAD;
                    float xv = (idx >= 0 && idx < d) ? xnorm[idx] : 0.0f;
                    sum += xv * W_conv[(size_t)f * K + kk];
                }
                float relu = sum > 0.0f ? sum : 0.0f;
                if (relu > maxv) maxv = relu;
            }
            pool_max[f] = maxv;
        }

        // fc
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int f = 0; f < F; f++) sum += pool_max[f] * W_fc[(size_t)f * C + c];
            logits[c] = sum;
        }

        // argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```