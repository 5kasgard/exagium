```hypothesis
Family: label-conv1d — a tiny 1D CNN with 8 filters of kernel size 5, ReLU, global max-pooling, and a linear head.
Why: Anomalies (spikes, level shifts, frequency changes) are local temporal patterns; convolution + max-pooling detects them better than a linear model on raw bytes while adding only ~800 parameters.
Failure signal: If dev accuracy does not exceed label-linear by ≥0.5% absolute, the extra complexity is not justified.
```

```python
"""label-conv1d: 1D CNN with global max-pooling for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: per-position z-score → Conv1D(8 filters, kernel=5, pad=2) → ReLU → GlobalMaxPool → Linear(2).
Adam lr=1e-3, L2=1e-4, batch=64, epochs=min(30, ceil(600000/n)).
Weights format (little-endian):
  magic(0x434E5631), d, nf, ks, C,
  mean[d], inv_std[d],
  conv_w[nf][ks], conv_b[nf],
  lin_w[nf][C], lin_b[C]  (all float32)."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1e-3, 1e-4, 64, 600000, 30
NF, KS, PAD = 8, 5, 2  # num_filters, kernel_size, padding (same)
MAGIC = 0x434E5631  # 'CNV1'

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

    # per-position z-score
    mu = X.mean(axis=0, dtype=np.float64)
    sd = X.std(axis=0, dtype=np.float64)
    sd[sd == 0] = 1.0
    inv_sd = 1.0 / sd
    Xn = (X.astype(np.float32) - mu.astype(np.float32)) * inv_sd.astype(np.float32)  # (n, d)

    # parameters
    conv_w = rng.normal(0, math.sqrt(2.0 / (KS * 1)), (NF, KS)).astype(np.float32)  # He init
    conv_b = np.zeros(NF, np.float32)
    lin_w = rng.normal(0, math.sqrt(2.0 / NF), (NF, C)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)
    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xn.shape[0]
    steps = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    for _ in range(steps):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]          # (b, d)
            yy = y[idx]          # (b,)
            b = x.shape[0]

            # forward
            # conv: (b, d, NF)
            conv_out = np.zeros((b, d, NF), np.float32)
            for f in range(NF):
                for k in range(KS):
                    pos = k - PAD
                    if 0 <= pos < d:
                        conv_out[:, pos, f] += x[:, pos] * conv_w[f, k]
                conv_out[:, :, f] += conv_b[f]
            relu = np.maximum(conv_out, 0)
            # global max pool + argmax
            pool = relu.max(axis=1)          # (b, NF)
            argmax = relu.argmax(axis=1)     # (b, NF)
            logits = pool @ lin_w + lin_b    # (b, C)

            # softmax cross-entropy gradient
            max_logit = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logit)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            grad_logits = (probs / b).astype(np.float32)   # (b, C)

            # backward linear
            grad_lin_w = pool.T @ grad_logits + L2 * lin_w
            grad_lin_b = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ lin_w.T               # (b, NF)

            # backward max pool
            grad_relu = np.zeros_like(relu)
            for i in range(b):
                for f in range(NF):
                    grad_relu[i, argmax[i, f], f] = grad_pool[i, f]

            # backward ReLU
            grad_conv = grad_relu * (conv_out > 0)

            # backward conv
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(NF):
                for k in range(KS):
                    pos = k - PAD
                    if 0 <= pos < d:
                        grad_conv_w[f, k] = (x[:, pos] * grad_conv[:, pos, f]).sum()
                grad_conv_b[f] = grad_conv[:, :, f].sum()

            grads = [grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    out = struct.pack("<5i", MAGIC, d, NF, KS, C)
    out += mu.astype("<f4").tobytes()
    out += inv_sd.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += lin_w.astype("<f4").tobytes()
    out += lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class (0/1). */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hdr = (int32_t*)wb;
    if (nw < 20 || hdr[0] != 0x434E5631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hdr[1], nf = hdr[2], ks = hdr[3], C = hdr[4];
    if (d != 64 || nf != 8 || ks != 5 || C != 2) { fprintf(stderr, "unexpected architecture\n"); return 3; }
    size_t expected = 20 + (size_t)d*4*2 + (size_t)nf*ks*4 + (size_t)nf*4 + (size_t)nf*C*4 + (size_t)C*4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float*)(hdr + 5);
    const float *inv_std = mean + d;
    const float *conv_w = inv_std + d;
    const float *conv_b = conv_w + (size_t)nf * ks;
    const float *lin_w = conv_b + nf;
    const float *lin_b = lin_w + (size_t)nf * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *pool = malloc(nf * sizeof(float));
    int pad = ks / 2;  // 2

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        float xn[64];
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mean[j]) * inv_std[j];

        // conv + ReLU + global max pool
        for (int f = 0; f < nf; f++) {
            float maxv = -1e30f;
            for (int t = 0; t < d; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < ks; kk++) {
                    int src = t + kk - pad;
                    if (src >= 0 && src < d) sum += xn[src] * conv_w[f*ks + kk];
                }
                if (sum < 0) sum = 0;
                if (sum > maxv) maxv = sum;
            }
            pool[f] = maxv;
        }

        // linear
        float best_score = -1e30f; unsigned char best = 0;
        for (int c = 0; c < C; c++) {
            float score = lin_b[c];
            for (int f = 0; f < nf; f++) score += pool[f] * lin_w[f*C + c];
            if (score > best_score) { best_score = score; best = (unsigned char)c; }
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```