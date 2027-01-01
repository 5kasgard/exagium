```hypothesis
Family: label-cnn1d (1D convolution + global max pooling + linear head).
Why: Anomalies are local temporal patterns (spike, level shift, frequency change) in 64-step sequences.
     A small CNN with kernel 5 captures these motifs better than per-position linear weights.
     Global max pooling gives translation invariance and a fixed-size representation.
     The model has ~400 parameters, trains fast, and inference is ~2560 multiply-adds per window.
Failure signal: Dev accuracy ≤ label-linear (≈0.95) or instructions per item > 2× label-linear.
```

```python
"""label-cnn1d: 1D CNN (8 filters, kernel 5) + global max pool + linear head.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Exports: magic 0x434E4E31, d, F, K, C; float32 mean[d], std[d],
         W_conv[F][K], b_conv[F], W_fc[F][C], b_fc[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
F, K = 8, 5          # filters, kernel size (odd)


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

    # per-position z-score (same as label-linear)
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = ((X - mu) / sd).astype(np.float32)          # (n, d)

    rng = np.random.default_rng(SEED)
    # conv weights: (F, K), biases: (F,)
    Wc = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    bc = np.zeros(F, np.float32)
    # fc weights: (F, C), biases: (C,)
    Wf = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    bf = np.zeros(C, np.float32)

    params = [Wc, bc, Wf, bf]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # precompute padded views for convolution (zero padding)
    pad = K // 2
    Xp = np.pad(Xn, ((0, 0), (pad, pad)), mode='constant')   # (n, d+2*pad)

    def forward(batch_idx):
        x = Xp[batch_idx]                     # (B, d+2*pad)
        B = x.shape[0]
        # conv: (B, d, F)
        conv = np.zeros((B, d, F), np.float32)
        for f in range(F):
            for k in range(K):
                conv[:, :, f] += x[:, k:k+d] * Wc[f, k]
            conv[:, :, f] += bc[f]
        np.maximum(conv, 0, out=conv)         # ReLU
        # global max pool over time -> (B, F)
        pool = conv.max(axis=1)
        # fc -> (B, C)
        logits = pool @ Wf + bf
        return conv, pool, logits

    def loss_grad(logits, yy):
        # softmax cross-entropy gradient
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return probs.astype(np.float32) / len(yy)   # (B, C)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            yy = y[idx]
            conv, pool, logits = forward(idx)
            g = loss_grad(logits, yy)                 # (B, C)

            # fc gradients
            gWf = pool.T @ g + L2 * Wf
            gbf = g.sum(axis=0)

            # pool gradients: route to max positions
            gpool = g @ Wf.T                          # (B, F)
            gconv = np.zeros_like(conv)
            for b in range(BATCH):
                for f in range(F):
                    max_pos = np.argmax(conv[b, :, f])
                    if conv[b, max_pos, f] > 0:       # ReLU active
                        gconv[b, max_pos, f] = gpool[b, f]

            # conv gradients
            gWc = np.zeros_like(Wc)
            gbc = np.zeros_like(bc)
            for f in range(F):
                gbc[f] = gconv[:, :, f].sum()
                for k in range(K):
                    gWc[f, k] = (Xp[idx, k:k+d] * gconv[:, :, f]).sum()
            gWc += L2 * Wc

            grads = [gWc, gbc, gWf, gbf]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # serialize
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<5i", magic, d, F, K, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += Wc.astype("<f4").tobytes()
    out += bc.astype("<f4").tobytes()
    out += Wf.astype("<f4").tobytes()
    out += bf.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: 1 byte class (0 or 1).
 * Weights layout (all float32 little-endian):
 *   int32 magic(0x434E4E31), d, F, K, C
 *   float mean[d], std[d]
 *   float W_conv[F][K], b_conv[F]
 *   float W_fc[F][C], b_fc[C] */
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
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hdr = (int32_t *)wb;
    if (hdr[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hdr[1], F = hdr[2], K = hdr[3], C = hdr[4];
    if (d <= 0 || F <= 0 || K <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    int pad = K / 2;
    long expected = 20L + 4L*d + 4L*d + 4L*F*K + 4L*F + 4L*F*C + 4L*C;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hdr + 5);
    const float *std  = mean + d;
    const float *Wc   = std + d;
    const float *bc   = Wc + (long)F * K;
    const float *Wf   = bc + F;
    const float *bf   = Wf + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xpad = malloc(sizeof(float) * (d + 2*pad));
    float *conv = malloc(sizeof(float) * d * F);
    float *pool = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* normalize and pad */
        for (int j = 0; j < pad; j++) xpad[j] = 0.0f;
        for (int j = 0; j < d; j++) xpad[pad + j] = (xi[j] - mean[j]) / std[j];
        for (int j = 0; j < pad; j++) xpad[d + pad + j] = 0.0f;

        /* convolution + ReLU */
        for (int f = 0; f < F; f++) {
            const float *w = Wc + (long)f * K;
            for (int t = 0; t < d; t++) {
                float sum = bc[f];
                for (int kk = 0; kk < K; kk++) sum += xpad[t + kk] * w[kk];
                conv[t * F + f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        /* global max pool */
        for (int f = 0; f < F; f++) {
            float m = conv[f];
            for (int t = 1; t < d; t++) {
                float v = conv[t * F + f];
                if (v > m) m = v;
            }
            pool[f] = m;
        }

        /* fully connected */
        for (int c = 0; c < C; c++) {
            float sum = bf[c];
            for (int f = 0; f < F; f++) sum += pool[f] * Wf[(long)f * C + c];
            logits[c] = sum;
        }

        /* argmax */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```