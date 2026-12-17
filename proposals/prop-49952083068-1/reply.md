```hypothesis
Family: label-cnn1d (1D CNN with global max pooling). 
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) in 64-sample windows. A small 1D CNN with a few filters can learn these motifs better than a linear model, while global max pooling yields a fixed-size representation for the linear head. The model is tiny (≈1KB weights) and inference is a few hundred FLOPs per item.
Failure signal: If dev accuracy ≤ label-linear (which we cannot see but must beat) or if inference cost exceeds label-linear by >2×, the family does not justify itself.
```

```python
"""label-cnn1d: 1D CNN with global max pooling for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only.
Architecture: per-position z-score normalization -> Conv1D (F filters, kernel K, padding=K//2, ReLU)
-> Global max pooling over time -> Linear (C classes). Exported as flat float32 arrays.
Weight format (little-endian):
  int32 magic=0x434E4E31, d, K, F, C
  float32 mean[d], std[d]
  float32 conv_w[F][K], conv_b[F]
  float32 fc_w[F][C], fc_b[C]
"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
K = 3          # kernel size
F = 16         # number of filters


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
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # per-position z-score
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = ((X - mu) / sd).astype(np.float32)          # (n, d)

    # padding for same-length conv
    pad = K // 2
    Xp = np.pad(Xn, ((0, 0), (pad, pad)), mode="constant")   # (n, d+2*pad)

    # initialize weights
    conv_w = rng.uniform(-1, 1, (F, K)).astype(np.float32) * math.sqrt(6.0 / K)
    conv_b = np.zeros(F, np.float32)
    fc_w   = rng.uniform(-1, 1, (F, C)).astype(np.float32) * math.sqrt(6.0 / F)
    fc_b   = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state  = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(Xp_batch):
        """Xp_batch: (b, d+2*pad) -> logits (b, C), also returns conv_out for backward"""
        b = Xp_batch.shape[0]
        # conv + ReLU
        conv_out = np.zeros((b, d, F), np.float32)
        for f in range(F):
            for k in range(K):
                conv_out[:, :, f] += Xp_batch[:, k:k+d] * conv_w[f, k]
            conv_out[:, :, f] += conv_b[f]
        np.maximum(conv_out, 0, out=conv_out)          # ReLU in-place
        # global max pooling
        pooled = conv_out.max(axis=1)                  # (b, F)
        # linear
        logits = pooled @ fc_w + fc_b                  # (b, C)
        return logits, conv_out, pooled

    def softmax_grad(logits, y_batch):
        b = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(b), y_batch] -= 1.0
        return (probs / b).astype(np.float32)          # dL/dlogits

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xp_b = Xp[idx]
            y_b  = y[idx]
            bsz  = len(idx)

            logits, conv_out, pooled = forward(Xp_b)
            g_logits = softmax_grad(logits, y_b)        # (b, C)

            # gradients
            g_fc_w = pooled.T @ g_logits + L2 * fc_w    # (F, C)
            g_fc_b = g_logits.sum(axis=0)               # (C,)
            g_pooled = g_logits @ fc_w.T                # (b, F)

            # max pooling gradient: route to argmax positions
            g_conv_out = np.zeros_like(conv_out)
            for i in range(bsz):
                for f in range(F):
                    pos = conv_out[i, :, f].argmax()
                    g_conv_out[i, pos, f] = g_pooled[i, f]

            # ReLU gradient
            g_conv_out[conv_out <= 0] = 0.0

            # conv gradients
            g_conv_w = np.zeros_like(conv_w)
            g_conv_b = np.zeros_like(conv_b)
            for f in range(F):
                for k in range(K):
                    g_conv_w[f, k] = np.sum(Xp_b[:, k:k+d] * g_conv_out[:, :, f]) + L2 * conv_w[f, k]
                g_conv_b[f] = g_conv_out[:, :, f].sum()

            grads = [g_conv_w, g_conv_b, g_fc_w, g_fc_b]
            t += 1
            for p, gr, (m, v) in zip(params, grads, state):
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # export
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<5i", magic, d, K, F, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Each input record = d bytes. Output = one byte class index (0..C-1).
 * Weight format: see train.py. C11, libc+libm only. */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    int pad = K / 2;
    long expected = 20L + 4L*(d + d + F*K + F + F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *conv_w = sd + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc((d + 2*pad) * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* normalize & pad */
        for (int j = 0; j < d; j++) {
            xn[pad + j] = (xi[j] - mu[j]) / sd[j];
        }
        for (int j = 0; j < pad; j++) {
            xn[j] = 0.0f;
            xn[pad + d + j] = 0.0f;
        }

        /* conv + ReLU */
        for (int f = 0; f < F; f++) {
            for (int j = 0; j < d; j++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    sum += xn[j + kk] * conv_w[(long)f * K + kk];
                }
                conv_out[(long)j * F + f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        /* global max pooling */
        for (int f = 0; f < F; f++) {
            float mx = -INFINITY;
            for (int j = 0; j < d; j++) {
                float v = conv_out[(long)j * F + f];
                if (v > mx) mx = v;
            }
            pooled[f] = mx;
        }

        /* linear */
        for (int c = 0; c < C; c++) logits[c] = fc_b[c];
        for (int f = 0; f < F; f++) {
            float pf = pooled[f];
            for (int c = 0; c < C; c++) logits[c] += pf * fc_w[(long)f * C + c];
        }

        /* argmax */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```