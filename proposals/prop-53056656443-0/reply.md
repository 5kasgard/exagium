```hypothesis
Family: label-conv1d-tiny. A minimal 1D convolution (4 filters, kernel 5, padding 2) + ReLU + global max-pool + linear head. The 64-sample windows are locally correlated (sinusoids); anomalies are local (spike, level shift, frequency change) so a tiny receptive field should capture them with far fewer parameters than label-linear (34 vs 128 weights) and lower inference cost. Failure: dev accuracy ≤ label-linear (0.9695) or instructions/item ≥ label-linear.
```

```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, EPOCHS = 1, 3e-3, 1e-4, 64, 30
NUM_FILTERS, KERNEL_SIZE = 4, 5
PADDING = KERNEL_SIZE // 2
MAGIC = 0x434E5631  # "CNV1"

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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]

    # per-position z-score
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = ((X - mu) / sd).astype(np.float32)  # (n, 64)

    rng = np.random.default_rng(SEED)
    # conv weights: (num_filters, kernel_size)
    Wc = (rng.uniform(-1, 1, (NUM_FILTERS, KERNEL_SIZE)) * math.sqrt(6.0 / KERNEL_SIZE)).astype(np.float32)
    bc = np.zeros(NUM_FILTERS, np.float32)
    # linear: (num_filters, C)
    Wl = (rng.uniform(-1, 1, (NUM_FILTERS, C)) * math.sqrt(6.0 / NUM_FILTERS)).astype(np.float32)
    bl = np.zeros(C, np.float32)

    params = [Wc, bc, Wl, bl]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(xb):
        # xb: (B, 64)
        B = xb.shape[0]
        # conv: (B, 64, NUM_FILTERS)
        conv_out = np.zeros((B, d, NUM_FILTERS), np.float32)
        for f in range(NUM_FILTERS):
            for k in range(KERNEL_SIZE):
                idx = k - PADDING
                if idx < 0:
                    conv_out[:, :idx or None, f] += xb[:, -idx:] * Wc[f, k]
                elif idx >= d:
                    conv_out[:, idx:, f] += xb[:, :d-idx] * Wc[f, k]
                else:
                    conv_out[:, idx:, f] += xb[:, :d-idx] * Wc[f, k]
        conv_out += bc
        np.maximum(conv_out, 0, out=conv_out)  # ReLU
        # global max pool over time -> (B, NUM_FILTERS)
        pooled = conv_out.max(axis=1)
        # linear
        logits = pooled @ Wl + bl
        return logits, pooled, conv_out

    def softmax_grad(logits, yb):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits, dtype=np.float32)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yb)), yb] -= 1.0
        return probs / len(yb)

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = Xn[idx], y[idx]
            logits, pooled, conv_out = forward(xb)
            g = softmax_grad(logits, yb)  # (B, C)
            # linear grads
            grad_Wl = pooled.T @ g + L2 * Wl
            grad_bl = g.sum(axis=0)
            # pool grad: (B, NUM_FILTERS)
            grad_pool = g @ Wl.T
            # max-pool backward: only max positions get gradient
            grad_conv = np.zeros_like(conv_out)
            for f in range(NUM_FILTERS):
                max_pos = conv_out[:, :, f].argmax(axis=1)
                grad_conv[np.arange(len(yb)), max_pos, f] = grad_pool[:, f]
            # ReLU mask
            grad_conv[conv_out == 0] = 0
            # conv grads
            grad_Wc = np.zeros_like(Wc)
            grad_bc = grad_conv.sum(axis=(0,1))
            for f in range(NUM_FILTERS):
                for k in range(KERNEL_SIZE):
                    idx_shift = k - PADDING
                    if idx_shift < 0:
                        grad_Wc[f, k] = (xb[:, -idx_shift:] * grad_conv[:, :idx_shift, f]).sum()
                    elif idx_shift >= d:
                        grad_Wc[f, k] = (xb[:, :d-idx_shift] * grad_conv[:, idx_shift:, f]).sum()
                    else:
                        grad_Wc[f, k] = (xb[:, :d-idx_shift] * grad_conv[:, idx_shift:, f]).sum()
            grad_Wc += L2 * Wc

            grads = [grad_Wc, grad_bc, grad_Wl, grad_bl]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # pack weights
    out = struct.pack("<5i", MAGIC, d, NUM_FILTERS, KERNEL_SIZE, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += Wc.astype("<f4").tobytes() + bc.astype("<f4").tobytes()
    out += Wl.astype("<f4").tobytes() + bl.astype("<f4").tobytes()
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
    if (nw < 20 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 4 || K != 5 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int PAD = K / 2;
    long expected = 20L + 4L * (2L * d + (long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *Wc = sd + d;
    const float *bc = Wc + (long)F * K;
    const float *Wl = bc + F;
    const float *bl = Wl + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float xn[64], conv[64][4], pooled[4], logits[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mu[j]) / sd[j];
        // conv + ReLU
        for (int f = 0; f < F; f++) {
            for (int t = 0; t < d; t++) {
                float sum = bc[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - PAD;
                    if (idx >= 0 && idx < d) sum += xn[idx] * Wc[f * K + kk];
                }
                conv[t][f] = sum > 0.0f ? sum : 0.0f;
            }
        }
        // global max pool
        for (int f = 0; f < F; f++) {
            float m = conv[0][f];
            for (int t = 1; t < d; t++) if (conv[t][f] > m) m = conv[t][f];
            pooled[f] = m;
        }
        // linear
        for (int c = 0; c < C; c++) {
            float sum = bl[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * Wl[f * C + c];
            logits[c] = sum;
        }
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```