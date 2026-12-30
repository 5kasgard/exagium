```hypothesis
Family: label-tinyconv — a tiny 1D CNN with 4 filters (kernel 5), global max pooling, and a linear head.
Why: anomalies (spike, level shift, frequency change) are local patterns that can appear at any position; a linear model lacks translation invariance. A small CNN captures position-invariant features with minimal parameters (~162 floats) and low compute (~1.3k FLOPs/item).
Failure signal: if dev accuracy ≤ label-linear, the anomalies are either not translation-invariant or the linear model already exploits positional cues sufficiently.
```

```python
"""label-tinyconv: tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score -> Conv1D(4 filters, kernel=5, ReLU) -> GlobalMaxPool -> Linear(2).
Adam lr=1e-3, L2=1e-4, batch=64, epochs=50, deterministic seed=12345.
Weights format (little-endian):
  int32 magic=0x54434E31, d=64, K=5, F=4, C=2
  float32 mean[d], std[d]
  float32 conv_w[F][K], conv_b[F]
  float32 fc_w[F][C], fc_b[C]
"""
import json, math, struct, sys

import numpy as np

SEED = 12345
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
KERNEL = 5
FILTERS = 4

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
    assert d == 64 and C == 2 and card["input"]["bytes"] == 64

    rng = np.random.default_rng(SEED)

    # per-position z-score on full training set
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xz = (X.astype(np.float32) - mu) / sd  # (n, d)

    # model parameters
    # conv: (F, K)
    scale = math.sqrt(6.0 / KERNEL)
    conv_w = (rng.uniform(-1, 1, (FILTERS, KERNEL)) * scale).astype(np.float32)
    conv_b = np.zeros(FILTERS, np.float32)
    # fc: (F, C)
    scale2 = math.sqrt(6.0 / FILTERS)
    fc_w = (rng.uniform(-1, 1, (FILTERS, C)) * scale2).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xz.shape[0]
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xz[idx]          # (b, d)
            yy = y[idx]          # (b,)

            # forward
            b = x.shape[0]
            # conv: for each filter, slide kernel
            conv_out = np.zeros((b, FILTERS, d - KERNEL + 1), np.float32)
            for f in range(FILTERS):
                for p in range(d - KERNEL + 1):
                    conv_out[:, f, p] = np.dot(x[:, p:p+KERNEL], conv_w[f]) + conv_b[f]
            h = np.maximum(conv_out, 0)  # ReLU
            # global max pool
            pooled = h.max(axis=2)       # (b, F)
            logits = pooled @ fc_w + fc_b  # (b, C)

            # softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            grad_logits = probs / b  # (b, C)

            # backprop
            grad_fc_w = pooled.T @ grad_logits + L2 * fc_w
            grad_fc_b = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ fc_w.T  # (b, F)

            # ReLU grad
            grad_h = grad_pooled[:, :, None] * (h > 0)  # (b, F, L)
            # conv grad
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(FILTERS):
                for p in range(KERNEL):
                    grad_conv_w[f, p] = np.dot(x[:, p:p+d-KERNEL+1].T, grad_h[:, f, :]).sum()  # wait, need correct indexing
            # Let's compute properly with loops for clarity (b small, d=64, F=4, K=5)
            grad_conv_w = np.zeros((FILTERS, KERNEL), np.float32)
            grad_conv_b = np.zeros(FILTERS, np.float32)
            for f in range(FILTERS):
                for p in range(KERNEL):
                    # x[:, p:p+L] where L = d-K+1
                    # grad_h[:, f, :] shape (b, L)
                    grad_conv_w[f, p] = np.sum(x[:, p:p+d-KERNEL+1] * grad_h[:, f, :]) + L2 * conv_w[f, p]
                grad_conv_b[f] = np.sum(grad_h[:, f, :]) + L2 * conv_b[f]

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    magic = 0x54434E31  # 'T C N 1' little-endian
    header = struct.pack("<5i", magic, d, KERNEL, FILTERS, C)
    body = (
        mu.astype("<f4").tobytes() +
        sd.astype("<f4").tobytes() +
        conv_w.astype("<f4").tobytes() +
        conv_b.astype("<f4").tobytes() +
        fc_w.astype("<f4").tobytes() +
        fc_b.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-tinyconv inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights format (little-endian):
 *   int32 magic=0x54434E31, d=64, K=5, F=4, C=2
 *   float32 mean[d], std[d]
 *   float32 conv_w[F][K], conv_b[F]
 *   float32 fc_w[F][C], fc_b[C]
 */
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
    if (nw < 20 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (d != 64 || K != 5 || F != 4 || C != 2) { fprintf(stderr, "unexpected architecture\n"); return 3; }
    long expected = 20 + 4L * (2L * d + (long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *xz = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * F * (d - K + 1));
    float *pooled = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // z-score
        for (int j = 0; j < d; j++) {
            xz[j] = (xi[j] - mean[j]) / std[j];
        }

        // conv + ReLU
        int L = d - K + 1;
        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int p = 0; p < L; p++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    sum += xz[p + kk] * conv_w[f * K + kk];
                }
                float val = sum > 0 ? sum : 0;
                conv_out[f * L + p] = val;
                if (val > maxv) maxv = val;
            }
            pooled[f] = maxv;
        }

        // fc
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) {
                sum += pooled[f] * fc_w[f * C + c];
            }
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```