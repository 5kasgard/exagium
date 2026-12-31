```hypothesis
Family: label-cnn1d – a tiny 1D CNN (8 filters, kernel 5, global average pooling, linear head).
Why: Anomalies are local (spike) or global (level/frequency shift); a small CNN captures temporal patterns better than per-position linear features while staying extremely fast and parameter-efficient (≈60 params).
Failure signal: dev accuracy ≤ label-linear (≈0.95) or inference cost > 2× label-linear.
```

```python
"""label-cnn1d: tiny 1D CNN for fixed-size ordinal byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: per-position z-score → Conv1D(8 filters, kernel=5, padding=same) → ReLU → GlobalAvgPool → Linear(2).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(200, ceil(200000/n)).
Weights format (little-endian):
  magic(0x434E4E31), d, C, F, K  (int32 each)
  mean[d], std[d]                (float32)
  conv_w[F][K], conv_b[F]        (float32)
  fc_w[F][C], fc_b[C]            (float32)
"""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 200000, 200
F, K = 8, 5          # filters, kernel size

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
    assert C == 2 and d == 64

    rng = np.random.default_rng(SEED)

    # per-position z-score on ALL training data
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = (X.astype(np.float32) - mu) / sd          # (n, d)

    # --- parameters ---
    conv_w = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    fc_w   = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    fc_b   = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state  = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xn.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    pad = K // 2

    def forward(batch):          # batch: (b, d)
        b = batch.shape[0]
        # conv1d same padding
        x = np.pad(batch, ((0,0),(pad,pad)), mode='constant')   # (b, d+2*pad)
        h = np.zeros((b, d, F), np.float32)
        for f in range(F):
            for k in range(K):
                h[:,:,f] += x[:, k:k+d] * conv_w[f, k]
            h[:,:,f] += conv_b[f]
        h = np.maximum(h, 0)                       # ReLU
        pool = h.mean(axis=1)                      # (b, F)
        logits = pool @ fc_w + fc_b                # (b, C)
        return logits, pool, h

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        prob = exp / exp.sum(axis=1, keepdims=True)
        prob[np.arange(len(yy)), yy] -= 1.0
        return prob / len(yy)                      # (b, C)

    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = Xn[idx], y[idx]
            logits, pool, h = forward(xb)
            g = softmax_grad(logits, yb)           # (b, C)

            # fc gradients
            grad_fc_w = pool.T @ g + L2 * fc_w
            grad_fc_b = g.sum(axis=0)

            # backprop through pool
            g_pool = g @ fc_w.T                    # (b, F)
            # backprop through ReLU
            g_h = (g_pool[:, None, :] / d) * (h > 0)   # (b, d, F)

            # conv gradients
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            x_pad = np.pad(xb, ((0,0),(pad,pad)), mode='constant')
            for f in range(F):
                for k in range(K):
                    grad_conv_w[f, k] = (x_pad[:, k:k+d] * g_h[:,:,f]).sum() + L2 * conv_w[f, k]
                grad_conv_b[f] = g_h[:,:,f].sum()

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # --- write weights ---
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<5i", magic, d, C, F, K)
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
 * Input record: d bytes (d=64). Output record: 1 byte class index (0 or 1). */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (C != 2 || d != 64 || F != 8 || K != 5) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int pad = K/2;
    long expected = 20L + 4L*d*2 + 4L*(F*K + F + F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mu   = (const float *)(hd + 5);
    const float *sd   = mu + d;
    const float *cw   = sd + d;
    const float *cb   = cw + (long)F*K;
    const float *fw   = cb + F;
    const float *fb   = fw + (long)F*C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *buf = malloc(sizeof(float)*d);
    float *conv_out = malloc(sizeof(float)*d*F);
    float *pool = malloc(sizeof(float)*F);
    float *logits = malloc(sizeof(float)*C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* normalize */
        for (int j = 0; j < d; j++) buf[j] = (xi[j] - mu[j]) / sd[j];

        /* conv1d same padding */
        for (int f = 0; f < F; f++) {
            for (int j = 0; j < d; j++) {
                float acc = cb[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - pad;
                    float val = (idx >= 0 && idx < d) ? buf[idx] : 0.0f;
                    acc += val * cw[f*K + kk];
                }
                conv_out[f*d + j] = acc > 0 ? acc : 0;   /* ReLU */
            }
        }

        /* global average pooling */
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int j = 0; j < d; j++) sum += conv_out[f*d + j];
            pool[f] = sum / d;
        }

        /* linear */
        for (int c = 0; c < C; c++) {
            float acc = fb[c];
            for (int f = 0; f < F; f++) acc += pool[f] * fw[f*C + c];
            logits[c] = acc;
        }

        /* argmax */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```