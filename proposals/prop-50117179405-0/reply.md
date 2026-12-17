```hypothesis
Family: label-tconv (tiny 1D convolution + global pooling + linear). The anomalies (spike, level shift, frequency change) are local temporal patterns in 64-sample sinusoids. A 1D conv with 8 filters of kernel 5 learns shift-invariant detectors for these patterns; global average pooling summarizes their presence; a final linear layer classifies. This uses ~60 parameters vs label-linear's ~16k, so it should be faster and more accurate if the inductive bias matches. Failure: dev accuracy ≤ label-linear (or ≤ majority baseline 0.895).
```

```python
"""label-tconv: tiny 1D conv (8 filters, kernel 5) + global avg pool + linear for 64-byte ordinal sequences.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Per-position z-scoring (like label-linear), then conv1d with ReLU, global average pooling, linear to 2 classes.
Weights: magic 0x54434E31, d=64, K=5, F=8, C=2; float32 mean[d], std[d]; conv_w[F][K], conv_b[F]; fc_w[F][C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
K, F, C = 5, 8, 2  # kernel, filters, classes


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
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # per-position z-score statistics
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Xz = ((X.astype(np.float32) - mean) / std)  # (n, d)

    # conv params: (F, K), (F,)
    Wc = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    bc = np.zeros(F, np.float32)
    # fc params: (F, C), (C,)
    Wf = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    bf = np.zeros(C, np.float32)

    params = [Wc, bc, Wf, bf]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def conv1d(x):  # x: (B, d) -> (B, d, F)
        B = x.shape[0]
        out = np.zeros((B, d, F), np.float32)
        pad = K // 2
        xp = np.pad(x, ((0, 0), (pad, pad)), mode='edge')
        for f in range(F):
            for k in range(K):
                out[:, :, f] += xp[:, k:k+d] * Wc[f, k]
            out[:, :, f] += bc[f]
        return np.maximum(out, 0)  # ReLU

    def forward(x):
        h = conv1d(x)          # (B, d, F)
        h = h.mean(axis=1)     # global avg pool -> (B, F)
        logits = h @ Wf + bf   # (B, C)
        return logits, h

    def softmax_grad(logits, yy):
        P = np.exp(logits - logits.max(axis=1, keepdims=True))
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = Xz[idx], y[idx]
            logits, h = forward(xb)
            g = softmax_grad(logits, yb)  # (B, C)
            # fc grads
            gWf = h.T @ g + L2 * Wf
            gbf = g.sum(axis=0)
            # backprop through pool (average)
            gh_pool = g @ Wf.T / d  # (B, F)
            # backprop through ReLU
            gh = gh_pool * (h[:, None, :] > 0).any(axis=1)  # wait, h is pooled, need pre-pool ReLU mask
            # Actually need to recompute pre-pool activations for mask
            # Let's recompute conv output for this batch
            h_conv = conv1d(xb)  # (B, d, F)
            mask = (h_conv > 0).astype(np.float32)
            gh_conv = np.zeros_like(h_conv)
            for f in range(F):
                gh_conv[:, :, f] = gh_pool[:, f][:, None] * mask[:, :, f]
            # conv grads
            gWc = np.zeros_like(Wc)
            gbc = np.zeros_like(bc)
            pad = K // 2
            xp = np.pad(xb, ((0, 0), (pad, pad)), mode='edge')
            for f in range(F):
                for k in range(K):
                    gWc[f, k] = (gh_conv[:, :, f] * xp[:, k:k+d]).sum() + L2 * Wc[f, k]
                gbc[f] = gh_conv[:, :, f].sum()
            grads = [gWc, gbc, gWf, gbf]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # export weights
    out = struct.pack("<5i", 0x54434E31, d, K, F, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += Wc.astype("<f4").tobytes()
    out += bc.astype("<f4").tobytes()
    out += Wf.astype("<f4").tobytes()
    out += bf.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-tconv inference: ./infer weights.bin in.rec N
 * 1D conv (8 filters, kernel 5) + global avg pool + linear. Input: 64 bytes per record.
 * Weights format: magic 0x54434E31, d, K, F, C; float32 mean[d], std[d], conv_w[F][K], conv_b[F], fc_w[F][C], fc_b[C]. */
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
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (d != 64 || K != 5 || F != 8 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20L + 4L * (2*d + F*K + F + F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xz = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * d * F);
    float *pool = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // z-score
        for (int j = 0; j < d; j++) xz[j] = (xi[j] - mean[j]) / std[j];

        // conv1d with ReLU, padding='edge'
        int pad = K / 2;
        for (int f = 0; f < F; f++) {
            for (int j = 0; j < d; j++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - pad;
                    if (idx < 0) idx = 0;
                    else if (idx >= d) idx = d - 1;
                    sum += xz[idx] * conv_w[(long)f * K + kk];
                }
                conv_out[(long)j * F + f] = sum > 0 ? sum : 0;
            }
        }

        // global average pool
        for (int f = 0; f < F; f++) {
            float s = 0;
            for (int j = 0; j < d; j++) s += conv_out[(long)j * F + f];
            pool[f] = s / d;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float s = fc_b[c];
            for (int f = 0; f < F; f++) s += pool[f] * fc_w[(long)f * C + c];
            logits[c] = s;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```