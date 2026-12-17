```hypothesis
Family: label-conv1d – a tiny 1D CNN with 4 filters of kernel size 3, global max‑pooling, and a linear output layer.
Why: Anomalies (spike, level shift, frequency change) are local patterns; convolutional filters can learn detectors for such patterns (e.g., high second derivative for spikes) while a linear model only sees per‑position independent contributions. The model adds only ~500 FLOPs/item, keeping CPU cost low.
Failure signal: If dev accuracy does not exceed label‑linear, the extra non‑linearity does not help for this task.
```

```python
"""label-conv1d: tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Architecture: per-position z-scoring -> 4 filters (kernel 3) -> ReLU -> global max pool -> linear (2 classes).
Weights format: magic 0x434F4E56 ('CONV'), d, C, F, K; float32 mean[d], std[d], Wf[F][K], bf[F], Wo[F][C], bo[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-2
L2 = 1e-4
BATCH = 64
EPOCHS = 100
F = 4          # number of filters
K = 3          # kernel size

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
    d, C = X.shape[1], card["classes"]
    rng = np.random.default_rng(SEED)

    # per-position normalization stats on full training set
    mean = X.mean(axis=0).astype(np.float32)
    std  = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Xn = ((X - mean) / std).astype(np.float32)   # (n, d)

    # initialize weights
    Wf = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    bf = np.zeros(F, np.float32)
    Wo = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    bo = np.zeros(C, np.float32)

    params = [Wf, bf, Wo, bo]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = Xn.shape[0]
    steps_per_epoch = math.ceil(n / BATCH)

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x, yy = Xn[idx], y[idx]
            bsz = len(yy)

            # forward
            # conv: (bsz, d-K+1, F)
            conv = np.zeros((bsz, d - K + 1, F), np.float32)
            for f in range(F):
                for k in range(K):
                    conv[:, :, f] += x[:, k:k + d - K + 1] * Wf[f, k]
                conv[:, :, f] += bf[f]
            relu = np.maximum(conv, 0)
            pool = relu.max(axis=1)                 # (bsz, F)
            logits = pool @ Wo + bo                   # (bsz, C)

            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yy] -= 1.0
            grad_logits = probs / bsz                 # (bsz, C)

            # backward
            grad_pool = grad_logits @ Wo.T            # (bsz, F)
            grad_relu = grad_pool[:, None, :] * (relu > 0)   # (bsz, d-K+1, F)

            grad_Wf = np.zeros_like(Wf)
            grad_bf = np.zeros_like(bf)
            for f in range(F):
                for k in range(K):
                    grad_Wf[f, k] = np.sum(grad_relu[:, :, f] * x[:, k:k + d - K + 1])
                grad_bf[f] = grad_relu[:, :, f].sum()
            grad_Wf += L2 * Wf

            grad_Wo = pool.T @ grad_logits + L2 * Wo
            grad_bo = grad_logits.sum(axis=0)

            grads = [grad_Wf, grad_bf, grad_Wo, grad_bo]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    magic = 0x434F4E56  # 'CONV'
    header = struct.pack("<5i", magic, d, C, F, K)
    body = (mean.tobytes() + std.tobytes() +
            Wf.astype("<f4").tobytes() + bf.astype("<f4").tobytes() +
            Wo.astype("<f4").tobytes() + bo.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input: d bytes per record (d=64). Output: one byte class (0 or 1). */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = (int)hd[1], C = (int)hd[2], F = (int)hd[3], K = (int)hd[4];
    if (d <= 0 || C <= 0 || C > 256 || F <= 0 || K <= 0 || K > d) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 20 + 4L * (2L * d + (long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *Wf   = std + d;
    const float *bf   = Wf + (long)F * K;
    const float *Wo   = bf + F;
    const float *bo   = Wo + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(sizeof(float) * d);
    float *conv = malloc(sizeof(float) * (d - K + 1) * F);
    float *pool = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) norm[j] = (xi[j] - mean[j]) / std[j];

        // convolution + ReLU
        for (int f = 0; f < F; f++) {
            const float *wf = Wf + (long)f * K;
            float b = bf[f];
            for (int p = 0; p <= d - K; p++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) sum += norm[p + kk] * wf[kk];
                conv[(long)p * F + f] = sum > 0 ? sum : 0;
            }
        }

        // global max pooling per filter
        for (int f = 0; f < F; f++) {
            float mx = conv[f];
            for (int p = 1; p <= d - K; p++) {
                float v = conv[(long)p * F + f];
                if (v > mx) mx = v;
            }
            pool[f] = mx;
        }

        // linear output
        for (int c = 0; c < C; c++) {
            float sum = bo[c];
            for (int f = 0; f < F; f++) sum += pool[f] * Wo[(long)f * C + c];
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