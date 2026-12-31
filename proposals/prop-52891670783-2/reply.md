```hypothesis
A tiny 1D CNN with 4 filters of kernel size 3, global max pooling, and a linear head can detect local anomalies (spikes, level shifts, frequency changes) better than a linear model while staying extremely fast. The convolution shares weights across time, capturing translation-invariant patterns like a spike's sharp derivative or a frequency shift's altered zero-crossing rate. Global max pooling preserves the strongest local response. If this fails to beat label-linear, the anomalies likely require longer-range context than kernel 3 provides.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
FILTERS = 4
KERNEL = 3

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
    d = card["input"]["bytes"]  # 64
    rng = np.random.default_rng(SEED)

    # normalize to [-1, 1]
    Xf = (X.astype(np.float32) - 127.5) / 127.5  # (n, d)

    # weights
    W_conv = rng.uniform(-1, 1, (FILTERS, KERNEL)).astype(np.float32) * math.sqrt(6.0 / KERNEL)
    b_conv = np.zeros(FILTERS, np.float32)
    W_lin = rng.uniform(-1, 1, (FILTERS, C)).astype(np.float32) * math.sqrt(6.0 / FILTERS)
    b_lin = np.zeros(C, np.float32)
    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xf.shape[0]
    steps = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    for _ in range(steps):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xf[idx]          # (B, d)
            yy = y[idx]          # (B,)

            # forward: conv1d with padding=1 -> (B, d, FILTERS)
            B = x.shape[0]
            pad = np.pad(x, ((0,0), (1,1)), mode='constant')  # (B, d+2)
            conv_out = np.zeros((B, d, FILTERS), np.float32)
            for f in range(FILTERS):
                w = W_conv[f]
                conv_out[:, :, f] = (pad[:, :d] * w[0] + pad[:, 1:d+1] * w[1] + pad[:, 2:d+2] * w[2]) + b_conv[f]
            h = np.maximum(conv_out, 0)  # ReLU
            # global max pooling over time -> (B, FILTERS)
            pool = h.max(axis=1)
            logits = pool @ W_lin + b_lin  # (B, C)

            # softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = probs / B  # (B, C)

            # backward
            grad_W_lin = pool.T @ grad_logits + L2 * W_lin
            grad_b_lin = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ W_lin.T  # (B, FILTERS)

            # max pooling backward: route gradient to max positions
            grad_h = np.zeros_like(h)
            for b in range(B):
                for f in range(FILTERS):
                    t_max = np.argmax(h[b, :, f])
                    grad_h[b, t_max, f] = grad_pool[b, f]

            # ReLU backward
            grad_conv = grad_h * (conv_out > 0)

            # conv backward
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            # pad gradient for input gradient (not needed for weights)
            for f in range(FILTERS):
                g = grad_conv[:, :, f]  # (B, d)
                grad_b_conv[f] = g.sum()
                # weights: correlate input patches with grad
                # patch0 = pad[:, :d], patch1 = pad[:, 1:d+1], patch2 = pad[:, 2:d+2]
                grad_W_conv[f, 0] = (pad[:, :d] * g).sum()
                grad_W_conv[f, 1] = (pad[:, 1:d+1] * g).sum()
                grad_W_conv[f, 2] = (pad[:, 2:d+2] * g).sum()
            grad_W_conv += L2 * W_conv

            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights: magic, d, C, FILTERS, KERNEL, then floats
    magic = 0x54434E31  # TCN1
    out = struct.pack("<5i", magic, d, C, FILTERS, KERNEL)
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()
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
    if (nw < 20 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (d != 64 || C != 2 || F != 4 || K != 3) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 20 + 4L * (F * K + F + F * C + C);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *W_conv = p; p += F * K;
    const float *b_conv = p; p += F;
    const float *W_lin = p; p += F * C;
    const float *b_lin = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(sizeof(float) * d * F);
    float *pool = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize input to [-1,1]
        float in[64];
        for (int j = 0; j < d; j++) in[j] = (xi[j] - 127.5f) / 127.5f;

        // conv1d with padding=1
        for (int f = 0; f < F; f++) {
            const float *w = W_conv + f * K;
            float bias = b_conv[f];
            for (int t = 0; t < d; t++) {
                float sum = bias;
                if (t > 0) sum += in[t-1] * w[0];
                sum += in[t] * w[1];
                if (t+1 < d) sum += in[t+1] * w[2];
                conv_out[t * F + f] = sum > 0 ? sum : 0;  // ReLU fused
            }
        }

        // global max pooling
        for (int f = 0; f < F; f++) {
            float mx = conv_out[f];
            for (int t = 1; t < d; t++) {
                float v = conv_out[t * F + f];
                if (v > mx) mx = v;
            }
            pool[f] = mx;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < F; f++) sum += pool[f] * W_lin[f * C + c];
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```