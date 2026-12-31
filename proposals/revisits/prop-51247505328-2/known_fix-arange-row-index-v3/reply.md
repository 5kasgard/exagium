```hypothesis
The anomaly task features local temporal patterns (spikes, level shifts, frequency changes) that a linear per-byte model cannot capture well. A tiny 1D convolution (8 filters of length 3) with ReLU and global max pooling, followed by a linear layer, should detect these patterns and improve accuracy over label-linear with only ~200 multiply-adds per item. If dev accuracy does not exceed label-linear by at least 1%, the extra complexity is not justified.
```

```python
"""label-anom1d: 1D conv + max pool + linear for fixed-byte anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Exports: magic 0x414E4F4D, d, F, L, C; float32 norm[d][256], Wf[F][L], bf[F], W2[F][C], b2[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
F, L = 8, 3          # 8 filters, length 3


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

    # per-position normalization
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    norm = ((np.arange(256, dtype=np.float32)[:, None] - mu) / sd).T   # (d,256)
    Xn = norm[np.arange(d), X.T].T                                     # (n,d)

    # parameters
    Wf = (rng.uniform(-1, 1, (F, L)) * math.sqrt(6.0 / L)).astype(np.float32)
    bf = np.zeros(F, np.float32)
    W2 = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [Wf, bf, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xn.shape[0]
    steps = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0
    for _ in range(steps):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = Xn[idx]                     # (b,d)
            yb = y[idx]
            b = xb.shape[0]

            # forward conv + ReLU
            conv = np.zeros((b, F, d - L + 1), np.float32)
            for f in range(F):
                for i in range(L):
                    conv[:, f, :] += xb[:, i:i - L + 1 + d] * Wf[f, i]
            conv += bf[:, None]
            h = np.maximum(conv, 0)          # (b,F,T)
            pool = h.max(axis=2)             # (b,F)
            logits = pool @ W2 + b2          # (b,C)

            # softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp = np.exp(logits)
            prob = exp / exp.sum(axis=1, keepdims=True)
            prob[np.arange(b), yb] -= 1.0
            grad = prob / b                  # (b,C)

            # backprop
            gW2 = pool.T @ grad + L2 * W2
            gb2 = grad.sum(axis=0)
            gpool = grad @ W2.T              # (b,F)
            gh = np.zeros_like(h)
            # max pool gradient: only max positions get gradient
            max_pos = h.argmax(axis=2)       # (b,F)
            for i in range(b):
                for f in range(F):
                    gh[i, f, max_pos[i, f]] = gpool[i, f]
            gconv = gh * (conv > 0)          # ReLU grad
            gWf = np.zeros_like(Wf)
            gbf = gconv.sum(axis=(0, 2))
            for f in range(F):
                for i in range(L):
                    gWf[f, i] = (xb[:, i:i - L + 1 + d] * gconv[:, f, :]).sum() + L2 * Wf[f, i]

            grads = [gWf, gbf, gW2, gb2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # export
    magic = 0x414E4F4D  # 'ANOM'
    header = struct.pack("<5i", magic, d, F, L, C)
    out = header
    out += norm.astype("<f4").tobytes()
    out += Wf.astype("<f4").tobytes()
    out += bf.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anom1d inference: ./infer weights.bin in.rec N
 * 1D conv (8 filters, len 3) + ReLU + global max pool + linear (2 classes). */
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
    if (nw < 20 || hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], L = hd[3], C = hd[4];
    if (d != 64 || F != 8 || L != 3 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20L + 4L * ((long)d * 256 + (long)F * L + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *norm = (const float *)(hd + 5);
    const float *Wf = norm + (long)d * 256;
    const float *bf = Wf + (long)F * L;
    const float *W2 = bf + F;
    const float *b2 = W2 + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(sizeof(float) * d);
    float *conv = malloc(sizeof(float) * F * (d - L + 1));
    float *pool = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) xn[j] = norm[(long)j * 256 + xi[j]];

        // conv + ReLU
        int T = d - L + 1;
        for (int f = 0; f < F; f++) {
            const float *wf = Wf + f * L;
            float b = bf[f];
            for (int t = 0; t < T; t++) {
                float sum = b;
                for (int l = 0; l < L; l++) sum += xn[t + l] * wf[l];
                conv[f * T + t] = sum > 0 ? sum : 0;
            }
        }

        // global max pool
        for (int f = 0; f < F; f++) {
            float m = conv[f * T];
            for (int t = 1; t < T; t++) if (conv[f * T + t] > m) m = conv[f * T + t];
            pool[f] = m;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int f = 0; f < F; f++) sum += pool[f] * W2[(long)f * C + c];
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