```hypothesis
Family: label-conv1d – a tiny 1D CNN with per-position standardization, 8 filters of kernel 5,
global max-pooling, and a 2-class linear head. The anomalies (spike, level shift, frequency change)
are local temporal patterns that convolutions capture better than a position-wise linear model.
The model has ~130 float32 parameters, so inference is a few hundred FLOPs per window.
If dev accuracy does not exceed the linear baseline by ≥0.5 pp, the added complexity is not justified.
```

```python
"""label-conv1d: 1D CNN for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position standardization -> conv1d(8 filters, kernel=5, pad=2) -> ReLU ->
global max pool -> linear(2). Trained with Adam, L2, fixed seed."""
import json, math, struct, sys

import numpy as np

KERNEL = 5
FILTERS = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x434F4E56  # 'CONV' little-endian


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
    d = X.shape[1]
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # per-position standardization
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Z = ((X.astype(np.float32) - mu) / sd)  # (n, d)

    # weights
    # conv: (FILTERS, KERNEL)
    Wc = (rng.uniform(-1, 1, (FILTERS, KERNEL)) * math.sqrt(6.0 / KERNEL)).astype(np.float32)
    bc = np.zeros(FILTERS, np.float32)
    # linear: (C, FILTERS)
    Wl = (rng.uniform(-1, 1, (C, FILTERS)) * math.sqrt(6.0 / FILTERS)).astype(np.float32)
    bl = np.zeros(C, np.float32)
    params = [Wc, bc, Wl, bl]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Z.shape[0]
    pad = KERNEL // 2
    Zpad = np.pad(Z, ((0, 0), (pad, pad)), mode='constant')  # (n, d+2*pad)

    def forward(z):
        # z: (batch, d)
        zp = np.pad(z, ((0, 0), (pad, pad)), mode='constant')
        # conv
        conv_out = np.zeros((z.shape[0], d, FILTERS), np.float32)
        for f in range(FILTERS):
            for i in range(d):
                conv_out[:, i, f] = (zp[:, i:i+KERNEL] @ Wc[f]) + bc[f]
        h = np.maximum(conv_out, 0)
        # global max pool
        pooled = h.max(axis=1)  # (batch, FILTERS)
        # linear
        logits = pooled @ Wl.T + bl
        return logits, pooled, h, conv_out

    def backward(z, pooled, h, conv_out, y_batch, grad_logits):
        batch = z.shape[0]
        # linear grads
        grad_Wl = grad_logits.T @ pooled + L2 * Wl
        grad_bl = grad_logits.sum(axis=0)
        grad_pooled = grad_logits @ Wl
        # max pool grads
        grad_h = np.zeros_like(h)
        for f in range(FILTERS):
            idx = np.argmax(h[:, :, f], axis=1)
            grad_h[np.arange(batch), idx, f] = grad_pooled[:, f]
        # ReLU grads
        grad_conv = grad_h * (conv_out > 0)
        # conv grads
        zp = np.pad(z, ((0, 0), (pad, pad)), mode='constant')
        grad_Wc = np.zeros_like(Wc)
        grad_bc = np.zeros_like(bc)
        for f in range(FILTERS):
            grad_bc[f] = grad_conv[:, :, f].sum()
            for i in range(d):
                grad_Wc[f] += (zp[:, i:i+KERNEL].T @ grad_conv[:, i, f]) / batch
        grad_Wc += L2 * Wc
        return [grad_Wc, grad_bc, grad_Wl, grad_bl]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits, pooled, h, conv_out = forward(z)
            # softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp = np.exp(logits)
            probs = exp / exp.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = (probs / len(yy)).astype(np.float32)
            grads = backward(z, pooled, h, conv_out, yy, grad_logits)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # pack weights: magic, d, KERNEL, FILTERS, C; then mu[d], sd[d], Wc[FILTERS*KERNEL], bc[FILTERS], Wl[C*FILTERS], bl[C]
    header = struct.pack("<5i", MAGIC, d, KERNEL, FILTERS, C)
    body = (mu.tobytes() + sd.tobytes() +
            Wc.astype("<f4").tobytes() + bc.astype("<f4").tobytes() +
            Wl.astype("<f4").tobytes() + bl.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d from header). Output: 1 byte class (0 or 1). */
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
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (d <= 0 || K <= 0 || F <= 0 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    int pad = K / 2;
    long expected = 20L + 4L * (2L * d + (long)F * K + F + (long)C * F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *Wc = sd + d;
    const float *bc = Wc + (long)F * K;
    const float *Wl = bc + F;
    const float *bl = Wl + (long)C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *zpad = malloc(sizeof(float) * (d + 2 * pad));
    float *conv_out = malloc(sizeof(float) * F);
    float *pooled = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // standardize + pad
        for (int j = 0; j < d; j++)
            zpad[pad + j] = (xi[j] - mu[j]) / sd[j];
        for (int j = 0; j < pad; j++) zpad[j] = zpad[d + pad + j] = 0.0f;

        // conv + ReLU + global max pool
        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int j = 0; j < d; j++) {
                float sum = bc[f];
                for (int kk = 0; kk < K; kk++)
                    sum += zpad[j + kk] * Wc[(long)f * K + kk];
                if (sum > maxv) maxv = sum;
            }
            pooled[f] = maxv > 0 ? maxv : 0;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = bl[c];
            for (int f = 0; f < F; f++)
                sum += pooled[f] * Wl[(long)c * F + f];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```