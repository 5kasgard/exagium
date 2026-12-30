```hypothesis
A tiny 1D CNN (16 filters, width 5, ReLU, global max‑pool, linear) captures local anomaly signatures (spikes, level shifts, frequency changes) better than a linear per‑byte model. With only ~130 parameters it stays ultra‑fast. If dev accuracy ≤ 0.97 the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

K = 16          # number of filters
F = 5           # filter width
C = 2           # classes
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 20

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
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]
    # dequantize to [-4, 4]
    X = (X_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0

    rng = np.random.default_rng(SEED)
    W_conv = (rng.normal(0, math.sqrt(2.0 / F), (K, F))).astype(np.float32)
    b_conv = np.zeros(K, np.float32)
    W_fc = (rng.normal(0, math.sqrt(2.0 / K), (K, C))).astype(np.float32)
    b_fc = np.zeros(C, np.float32)
    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    L_out = d - F + 1  # 60

    def get_patches(X_batch):
        return np.lib.stride_tricks.sliding_window_view(X_batch, F, axis=1)  # (B, L_out, F)

    def forward(patches):
        conv_out = patches @ W_conv.T + b_conv
        relu_out = np.maximum(conv_out, 0)
        pool_out = relu_out.max(axis=1)
        logits = pool_out @ W_fc + b_fc
        return logits, pool_out, relu_out, conv_out

    def loss_grad(logits, y_batch):
        max_logits = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_batch)), y_batch] -= 1.0
        return probs / len(y_batch)

    t = 0
    for _ in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            X_batch = X[idx]
            y_batch = y[idx]
            patches = get_patches(X_batch)
            logits, pool_out, relu_out, conv_out = forward(patches)
            grad_logits = loss_grad(logits, y_batch)

            # backprop
            grad_W_fc = pool_out.T @ grad_logits + L2 * W_fc
            grad_b_fc = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ W_fc.T

            B = patches.shape[0]
            grad_relu = np.zeros_like(relu_out)
            for b in range(B):
                for k in range(K):
                    max_idx = np.argmax(relu_out[b, :, k])
                    grad_relu[b, max_idx, k] = grad_pool[b, k]
            grad_conv = grad_relu * (conv_out > 0)
            grad_W_conv = np.einsum('blf,blk->kf', patches, grad_conv) + L2 * W_conv
            grad_b_conv = grad_conv.sum(axis=(0,1))

            grads = [grad_W_conv, grad_b_conv, grad_W_fc, grad_b_fc]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<4i", magic, K, F, C)
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_fc.astype("<f4").tobytes()
    out += b_fc.astype("<f4").tobytes()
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int K = hd[1], F = hd[2], C = hd[3];
    if (C != 2 || K <= 0 || F <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int d = 64;
    int L_out = d - F + 1;
    long expected = 16 + 4L * ((long)K * F + K + (long)K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W_conv = (const float *)(hd + 4);
    const float *b_conv = W_conv + (long)K * F;
    const float *W_fc = b_conv + K;
    const float *b_fc = W_fc + (long)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *pool_out = malloc(sizeof(float) * K);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int f = 0; f < K; f++) {
            float max_val = -1e30f;
            for (int l = 0; l < L_out; l++) {
                float sum = b_conv[f];
                const float *w = W_conv + (long)f * F;
                for (int j = 0; j < F; j++) {
                    float val = (xi[l + j] / 255.0f) * 8.0f - 4.0f;
                    sum += val * w[j];
                }
                if (sum < 0) sum = 0;
                if (sum > max_val) max_val = sum;
            }
            pool_out[f] = max_val;
        }

        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int f = 0; f < K; f++)
                sum += pool_out[f] * W_fc[(long)f * C + c];
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++)
            if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```