```hypothesis
Family: label-tinycnn (tiny CNN: 3x3 conv, 8 filters, ReLU, global avg pool, linear).
Why: The 8x8 digit images have strong 2D local structure; a tiny CNN exploits translation invariance with minimal parameters (~300) and compute (~10k ops/item), far fewer than kNN (2.2M ops) or GBDT (41k ops). It should surpass linear (0.9613) and approach MLP (0.9770) at lower latency than MLP.
Failure signal: If dev accuracy ≤ 0.965 or instructions/item > 12000, the 2D inductive bias doesn't help enough or the model is too small.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 0.05
BATCH = 64
EPOCHS = 40
N_FILTERS = 8
KERNEL = 3
PADDING = 1
L2 = 1e-4
MOMENTUM = 0.9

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
    assert d == 64
    C = card["classes"]

    X = X.astype(np.float32)
    mean = X.mean(axis=0)
    std = X.std(axis=0) + 1e-6
    X = (X - mean) / std
    X = X.reshape(n, 1, 8, 8)

    rng = np.random.default_rng(SEED)
    fan_in = KERNEL * KERNEL
    conv_w = rng.normal(0, math.sqrt(2.0 / fan_in), (N_FILTERS, fan_in)).astype(np.float32)
    conv_b = np.zeros(N_FILTERS, np.float32)
    fc_w = rng.normal(0, math.sqrt(2.0 / N_FILTERS), (C, N_FILTERS)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    v_conv_w = np.zeros_like(conv_w)
    v_conv_b = np.zeros_like(conv_b)
    v_fc_w = np.zeros_like(fc_w)
    v_fc_b = np.zeros_like(fc_b)

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        lr = LR * (1.0 - epoch / EPOCHS)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = X[idx]
            yy = y[idx]
            b = x.shape[0]

            x_pad = np.pad(x, ((0,0),(0,0),(1,1),(1,1)), mode='constant')
            patches = np.lib.stride_tricks.sliding_window_view(x_pad, (KERNEL, KERNEL), axis=(2,3))
            patches = patches.reshape(b, 8, 8, fan_in)

            conv_out = patches @ conv_w.T + conv_b.reshape(1,1,1,N_FILTERS)
            relu_out = np.maximum(conv_out, 0)
            pool_out = relu_out.mean(axis=(1,2))
            logits = pool_out @ fc_w.T + fc_b

            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            grad_logits = probs / b

            grad_fc_w = grad_logits.T @ pool_out + L2 * fc_w
            grad_fc_b = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ fc_w

            grad_relu = np.zeros_like(relu_out)
            for fi in range(N_FILTERS):
                grad_relu[:,:, :, fi] = grad_pool[:, fi:fi+1] / 64.0
            grad_conv = grad_relu * (conv_out > 0)
            grad_conv_flat = grad_conv.reshape(b, 64, N_FILTERS)
            patches_flat = patches.reshape(b, 64, fan_in)

            grad_conv_w = grad_conv_flat.transpose(2,0,1) @ patches_flat / b
            grad_conv_w = grad_conv_w.transpose(1,2,0).sum(axis=0) + L2 * conv_w
            grad_conv_b = grad_conv.sum(axis=(0,1,2)) / b

            v_conv_w = MOMENTUM * v_conv_w + lr * grad_conv_w
            v_conv_b = MOMENTUM * v_conv_b + lr * grad_conv_b
            v_fc_w = MOMENTUM * v_fc_w + lr * grad_fc_w
            v_fc_b = MOMENTUM * v_fc_b + lr * grad_fc_b

            conv_w -= v_conv_w
            conv_b -= v_conv_b
            fc_w -= v_fc_w
            fc_b -= v_fc_b

    magic = 0x434E4E31
    out = struct.pack("<6i", magic, d, N_FILTERS, C, KERNEL, PADDING)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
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
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], C = hd[3], K = hd[4], PAD = hd[5];
    if (d != 64 || K != 3 || PAD != 1) { fprintf(stderr, "unsupported config\n"); return 3; }
    long expected = 24 + 4L * (d * 2 + F * K * K + F + C * F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 6);
    const float *std = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + F * K * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float in_norm[64];
    float conv_out[8][8];
    float pool_out[8];
    float logits[10];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) in_norm[j] = (xi[j] - mean[j]) / std[j];

        for (int fi = 0; fi < F; fi++) {
            for (int h = 0; h < 8; h++) {
                for (int w = 0; w < 8; w++) {
                    float val = conv_b[fi];
                    for (int kh = 0; kh < K; kh++) {
                        for (int kw = 0; kw < K; kw++) {
                            int ih = h + kh - 1;
                            int iw = w + kw - 1;
                            if (ih >= 0 && ih < 8 && iw >= 0 && iw < 8) {
                                val += in_norm[ih * 8 + iw] * conv_w[fi * K * K + kh * K + kw];
                            }
                        }
                    }
                    conv_out[h][w] = val > 0 ? val : 0;
                }
            }
            float sum = 0;
            for (int h = 0; h < 8; h++) for (int w = 0; w < 8; w++) sum += conv_out[h][w];
            pool_out[fi] = sum / 64.0f;
        }

        for (int c = 0; c < C; c++) {
            float val = fc_b[c];
            for (int fi = 0; fi < F; fi++) val += pool_out[fi] * fc_w[c * F + fi];
            logits[c] = val;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```