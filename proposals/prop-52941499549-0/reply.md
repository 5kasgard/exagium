```hypothesis
Family: label-conv1d (1D convolution + global average pooling + linear).
Why: The data are 64-step quantized sinusoids; anomalies are local (spike, level shift, frequency change). A small 1D convolution (kernel 3, 8 filters) captures local temporal patterns better than a linear model, while global average pooling keeps parameters tiny (≈200). Inference is a few hundred FLOPs per item, far below label-linear's table lookups.
Failure: If dev accuracy ≤ label-linear (≈0.97) or instructions/item ≥ label-linear, the family does not justify itself.
```

```python
"""label-conv1d: 1D conv (kernel=3, 8 filters) + global avg pool + linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Weights format (little-endian):
  magic=0x434F4E56, d=64, C=2, F=8, K=3
  mean[d], std[d] (float32)
  W_conv[F][K], b_conv[F] (float32)
  W_lin[F][C], b_lin[C] (float32)
Deterministic (seed 1), Adam lr=1e-3, L2=1e-4, batch=64, epochs=50."""
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, EPOCHS = 1, 1e-3, 1e-4, 64, 50
F, K = 8, 3          # filters, kernel size
MAGIC = 0x434F4E56   # 'CONV'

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
    assert d == 64 and C == 2 and F == 8 and K == 3

    rng = np.random.default_rng(SEED)
    # per-position standardization
    mu = X.mean(axis=0, dtype=np.float64)
    sd = X.std(axis=0, dtype=np.float64) + 1e-8
    Z = ((X - mu) / sd).astype(np.float32)          # (n, d)
    n = Z.shape[0]
    out_len = d - K + 1                            # 62

    # parameters
    Wc = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    bc = np.zeros(F, np.float32)
    Wl = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    bl = np.zeros(C, np.float32)
    params = [Wc, bc, Wl, bl]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(z):
        # z: (batch, d)
        # conv
        conv_out = np.zeros((z.shape[0], F, out_len), np.float32)
        for f in range(F):
            for k in range(K):
                conv_out[:, f, :] += z[:, k:k+out_len] * Wc[f, k]
            conv_out[:, f, :] += bc[f]
        h = np.maximum(conv_out, 0)                # ReLU
        pool = h.mean(axis=2)                      # (batch, F)
        logits = pool @ Wl + bl                    # (batch, C)
        return logits, pool, h

    def loss_grad(logits, yy):
        # softmax cross-entropy gradient
        maxl = logits.max(axis=1, keepdims=True)
        exp = np.exp(logits - maxl)
        prob = exp / exp.sum(axis=1, keepdims=True)
        prob[np.arange(len(yy)), yy] -= 1.0
        return (prob / len(yy)).astype(np.float32)

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z, yy = Z[idx], y[idx]
            logits, pool, h = forward(z)
            g = loss_grad(logits, yy)              # (batch, C)

            # gradients
            grad_Wl = pool.T @ g + L2 * Wl
            grad_bl = g.sum(axis=0)
            g_pool = g @ Wl.T                      # (batch, F)
            g_h = np.zeros_like(h)
            for f in range(F):
                g_h[:, f, :] = g_pool[:, f, None] / out_len
            g_h *= (h > 0)                         # ReLU grad

            grad_Wc = np.zeros_like(Wc)
            grad_bc = np.zeros_like(bc)
            for f in range(F):
                for k in range(K):
                    grad_Wc[f, k] = (z[:, k:k+out_len] * g_h[:, f, :]).sum(axis=0)
                grad_Wc[f] += L2 * Wc[f]
                grad_bc[f] = g_h[:, f, :].sum()

            grads = [grad_Wc, grad_bc, grad_Wl, grad_bl]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # write weights
    out = struct.pack("<5i", MAGIC, d, C, F, K)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += Wc.astype("<f4").tobytes() + bc.astype("<f4").tobytes()
    out += Wl.astype("<f4").tobytes() + bl.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1). */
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
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (d != 64 || C != 2 || F != 8 || K != 3) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 20 + 4L * (2L*d + F*K + F + F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *Wc = sd + d;
    const float *bc = Wc + F * K;
    const float *Wl = bc + F;
    const float *bl = Wl + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    const int out_len = d - K + 1;               // 62
    float z[64], h[8][62], pool[8], logits[2];
    unsigned char best;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) z[j] = (xi[j] - mu[j]) / sd[j];

        for (int f = 0; f < F; f++) {
            float sum_pool = 0.0f;
            for (int t = 0; t < out_len; t++) {
                float acc = bc[f];
                for (int kk = 0; kk < K; kk++) acc += z[t + kk] * Wc[f * K + kk];
                float val = acc > 0.0f ? acc : 0.0f;
                h[f][t] = val;
                sum_pool += val;
            }
            pool[f] = sum_pool / out_len;
        }

        for (int c = 0; c < C; c++) {
            float acc = bl[c];
            for (int f = 0; f < F; f++) acc += pool[f] * Wl[f * C + c];
            logits[c] = acc;
        }

        best = 0;
        if (logits[1] > logits[0]) best = 1;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```