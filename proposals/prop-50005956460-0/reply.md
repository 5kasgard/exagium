```hypothesis
Family: label-cnn1d (1D CNN with global average pooling).  
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) in 64-sample windows. A small 1D convolution (kernel 5, 32 filters) with ReLU and global average pooling captures translation-invariant features better than per-byte linear weights, while staying extremely lightweight (≈2k parameters).  
Failure signal: If dev accuracy ≤ label-linear (≈0.90) or inference cost exceeds 2× label-linear, the family is not justified.
```

```python
"""label-cnn1d: 1D CNN (kernel 5, 32 filters) + global average pooling + linear head.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Weights format (little-endian):
  magic=0x434E4E31, d=64, C=2, F=32, K=5
  mean[d], std[d] (float32)
  conv_w[F][1][K], conv_b[F] (float32)
  fc_w[F][C], fc_b[C] (float32)"""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
F, K = 32, 5  # filters, kernel size (odd, padding=(K-1)//2)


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
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # per-byte normalization
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = (X.astype(np.float32) - mu) / sd  # (n, d)

    # reshape for conv1d: (n, 1, d)
    Xn = Xn[:, None, :]
    n = Xn.shape[0]

    # He init for conv
    conv_w = rng.normal(0, math.sqrt(2.0 / (1 * K)), size=(F, 1, K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    fc_w = rng.normal(0, math.sqrt(2.0 / F), size=(F, C)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    pad = (K - 1) // 2
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x, yy = Xn[idx], y[idx]
            bsz = x.shape[0]

            # forward
            # conv1d: (bsz, 1, d) -> (bsz, F, d)
            # manual im2col for small kernel
            col = np.lib.stride_tricks.sliding_window_view(np.pad(x, ((0,0),(0,0),(pad,pad)), mode='constant'), K, axis=2)  # (bsz,1,d,K)
            col = col.reshape(bsz, d, K)
            z = np.einsum('bdk,fk->bfd', col, conv_w.reshape(F, K)) + conv_b[:, None]  # (bsz, F, d)
            h = np.maximum(z, 0)  # ReLU
            # global average pool over time
            gp = h.mean(axis=2)  # (bsz, F)
            logits = gp @ fc_w + fc_b  # (bsz, C)

            # softmax + cross-entropy grad
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yy] -= 1.0
            grad_logits = probs / bsz  # (bsz, C)

            # fc grads
            grad_fc_w = gp.T @ grad_logits + L2 * fc_w
            grad_fc_b = grad_logits.sum(axis=0)

            # backprop through pool and relu
            grad_gp = grad_logits @ fc_w.T  # (bsz, F)
            grad_h = grad_gp[:, :, None] / d  # (bsz, F, d)
            grad_z = grad_h * (z > 0)

            # conv grads via im2col
            grad_conv_w = np.einsum('bfd,bdk->fk', grad_z, col).reshape(F, 1, K) + L2 * conv_w
            grad_conv_b = grad_z.sum(axis=(0, 2))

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
    magic, d, C, F, K = 0x434E4E31, 64, 2, 32, 5
    out = struct.pack("<5i", magic, d, C, F, K)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes() + fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights format (see train.py): magic, d, C, F, K, mean[d], std[d], conv_w[F][K], conv_b[F], fc_w[F][C], fc_b[C]. */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (d != 64 || C != 2 || F != 32 || K != 5) { fprintf(stderr, "bad dims\n"); return 3; }
    int pad = (K - 1) / 2;
    long expected = 20L + 4L * (d + d + F * K + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + F * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *in_buf = malloc(d * sizeof(float));
    float *conv_out = malloc(F * d * sizeof(float));
    float *gp = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++)
            in_buf[j] = (xi[j] - mean[j]) / std[j];

        // conv1d with padding (valid on padded input)
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * K;
            float b = conv_b[f];
            for (int t = 0; t < d; t++) {
                float acc = b;
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - pad;
                    if (idx >= 0 && idx < d)
                        acc += in_buf[idx] * w[kk];
                }
                conv_out[f * d + t] = acc > 0 ? acc : 0; // ReLU
            }
        }

        // global average pool
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int t = 0; t < d; t++) sum += conv_out[f * d + t];
            gp[f] = sum / d;
        }

        // fc
        for (int c = 0; c < C; c++) {
            float acc = fc_b[c];
            for (int f = 0; f < F; f++) acc += gp[f] * fc_w[f * C + c];
            logits[c] = acc;
        }

        // argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++)
            if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```