```hypothesis
Family: label-tcn1 (tiny 1D CNN). The anomaly types (spike, level shift, frequency change) are local temporal patterns.
A 4-filter, kernel-7 convolution with ReLU and global max-pooling captures these with ~1.8k multiply-adds/item.
Beats label-linear (which only sees per-position statistics) on dev accuracy; if dev accuracy <= label-linear, the family is not justified.
```
```python
"""label-tcn1: tiny 1D CNN for 64-byte ordinal sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score -> Conv1D(4 filters, kernel=7, valid) -> ReLU -> GlobalMaxPool -> Linear(4->2).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)). Deterministic seed=1.
Weights format (little-endian):
  magic=0x54434E31 (TCN1), d=64, K=7, F=4, C=2
  mean[d] float32, std[d] float32
  W_conv[F][K] float32, b_conv[F] float32
  W_fc[F][C] float32, b_fc[C] float32
"""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
K, F, C = 7, 4, 2  # kernel, filters, classes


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
    assert d == 64 and C == card["classes"]

    rng = np.random.default_rng(SEED)

    # per-position z-score
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xz = (X.astype(np.float32) - mu) / sd  # (n, d)

    # init weights
    Wc = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    bc = np.zeros(F, np.float32)
    Wf = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    bf = np.zeros(C, np.float32)
    params = [Wc, bc, Wf, bf]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    T = n - K + 1  # 58
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = Xz[idx]           # (B, d)
            yb = y[idx]            # (B,)
            B = xb.shape[0]

            # forward conv: (B, T, F)
            h = np.zeros((B, T, F), np.float32)
            for f in range(F):
                for j in range(K):
                    h[:, :, f] += xb[:, j:j+T] * Wc[f, j]
            h += bc
            h = np.maximum(h, 0)   # ReLU

            # global max pool over time: (B, F)
            h_max = h.max(axis=1)

            # linear
            logits = h_max @ Wf + bf  # (B, C)

            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_logits = probs / B  # (B, C)

            # grad Wf, bf
            grad_Wf = h_max.T @ grad_logits + L2 * Wf
            grad_bf = grad_logits.sum(axis=0)

            # grad h_max
            grad_hmax = grad_logits @ Wf.T  # (B, F)

            # grad through max pool: route gradient to max positions
            grad_h = np.zeros_like(h)
            for b in range(B):
                for f in range(F):
                    t_max = np.argmax(h[b, :, f])
                    grad_h[b, t_max, f] = grad_hmax[b, f]

            # grad through ReLU
            grad_h[h <= 0] = 0

            # grad Wc, bc
            grad_Wc = np.zeros_like(Wc)
            grad_bc = grad_h.sum(axis=(0, 1))
            for f in range(F):
                for j in range(K):
                    grad_Wc[f, j] = (xb[:, j:j+T] * grad_h[:, :, f]).sum() + L2 * Wc[f, j]

            grads = [grad_Wc, grad_bc, grad_Wf, grad_bf]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * g * g
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights
    magic = 0x54434E31  # TCN1
    expected = 16 + 4 * (d * 2 + F * K + F + F * C + C)
    out = struct.pack("<5i", magic, d, K, F, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += Wc.astype("<f4").tobytes()
    out += bc.astype("<f4").tobytes()
    out += Wf.astype("<f4").tobytes()
    out += bf.astype("<f4").tobytes()
    assert len(out) == expected, f"{len(out)} != {expected}"
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-tcn1 inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0 or 1). */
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
    if (d != 64 || K != 7 || F != 4 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int T = d - K + 1;  // 58
    long expected = 20L + 4L * (d * 2 + F * K + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *Wc = sd + d;
    const float *bc = Wc + (long)F * K;
    const float *Wf = bc + F;
    const float *bf = Wf + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float xz[64];
    float h[T][4];
    float hmax[4];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // z-score
        for (int j = 0; j < d; j++) xz[j] = (xi[j] - mu[j]) / sd[j];

        // conv + ReLU
        for (int t = 0; t < T; t++) {
            for (int f = 0; f < F; f++) {
                float sum = bc[f];
                for (int j = 0; j < K; j++) sum += xz[t + j] * Wc[f * K + j];
                h[t][f] = sum > 0 ? sum : 0;
            }
        }

        // global max pool
        for (int f = 0; f < F; f++) {
            float m = h[0][f];
            for (int t = 1; t < T; t++) if (h[t][f] > m) m = h[t][f];
            hmax[f] = m;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = bf[c];
            for (int f = 0; f < F; f++) sum += hmax[f] * Wf[f * C + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```