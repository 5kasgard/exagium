```hypothesis
Family: label-conv-gmp (small 1D conv + global max pooling). Anomalies are local temporal patterns (spike, step, frequency change) that a few wide kernels can detect; global max pooling aggregates the strongest response. A tiny conv net (8 filters, kernel 5) has far fewer parameters than label-linear's per-byte tables, so it should be faster and more accurate. If it fails to beat label-linear, the anomalies are either not local enough or the quantization destroys the high-frequency cues the conv relies on.
```

```python
"""label-conv-gmp: small 1D convolution + global max pooling + linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic, d, F, K, C, conv_W[F,K], conv_b[F], fc_W[F,C], fc_b[C] (all float32)."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, EPOCHS = 1e-3, 1e-4, 64, 60
F, K = 8, 5          # 8 filters, kernel size 5
MAGIC = 0x434F4E56   # 'CONV'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def dequant(x):
    # (byte/255)*8 - 4  -> float32
    return (x.astype(np.float32) * (8.0/255.0) - 4.0)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    X = dequant(X_bytes)                     # (n, 64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # Xavier init for conv
    conv_W = rng.normal(0, math.sqrt(2.0/(K)), (F, K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    fc_W = rng.normal(0, math.sqrt(2.0/F), (F, C)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_W, conv_b, fc_W, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(x):
        # x: (B, 64)
        B = x.shape[0]
        # conv: (B, 60, F)
        conv_out = np.zeros((B, d - K + 1, F), np.float32)
        for f in range(F):
            for k in range(K):
                conv_out[:, :, f] += x[:, k:k+d-K+1] * conv_W[f, k]
            conv_out[:, :, f] += conv_b[f]
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # global max pooling over time -> (B, F)
        pooled = conv_out.max(axis=1)
        # fc
        logits = pooled @ fc_W + fc_b
        return logits, pooled, conv_out

    def backward(pooled, conv_out, g_logits, x):
        B = x.shape[0]
        # fc grads
        g_fc_W = pooled.T @ g_logits
        g_fc_b = g_logits.sum(axis=0)
        g_pooled = g_logits @ fc_W.T
        # max pooling grad: route gradient to max positions
        g_conv = np.zeros_like(conv_out)
        for b in range(B):
            for f in range(F):
                max_pos = np.argmax(conv_out[b, :, f])
                g_conv[b, max_pos, f] = g_pooled[b, f]
        # ReLU grad
        g_conv[conv_out == 0] = 0
        # conv grads
        g_conv_W = np.zeros_like(conv_W)
        g_conv_b = np.zeros_like(conv_b)
        for f in range(F):
            g_conv_b[f] = g_conv[:, :, f].sum()
            for k in range(K):
                g_conv_W[f, k] = (x[:, k:k+d-K+1] * g_conv[:, :, f]).sum()
        return g_conv_W, g_conv_b, g_fc_W, g_fc_b

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            logits, pooled, conv_out = forward(xb)
            # softmax + cross-entropy grad
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            g_logits = probs / len(yb)
            # backward
            g_conv_W, g_conv_b, g_fc_W, g_fc_b = backward(pooled, conv_out, g_logits, xb)
            # L2
            g_conv_W += L2 * conv_W
            g_fc_W += L2 * fc_W
            grads = [g_conv_W, g_conv_b, g_fc_W, g_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9**t)
                v_hat = v / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights
    out = struct.pack("<5i", MAGIC, d, F, K, C)
    out += conv_W.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_W.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-conv-gmp inference: ./infer weights.bin in.rec N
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
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 5 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 20 + (size_t)F*K*4 + F*4 + F*C*4 + C*4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *conv_W = p; p += F*K;
    const float *conv_b = p; p += F;
    const float *fc_W = p; p += F*C;
    const float *fc_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc((d-K+1) * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // dequantize: (byte/255)*8 - 4
        float xf[64];
        for (int j = 0; j < d; j++) xf[j] = xi[j] * (8.0f/255.0f) - 4.0f;

        // conv + ReLU
        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int t = 0; t <= d-K; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++)
                    sum += xf[t+kk] * conv_W[f*K + kk];
                if (sum < 0) sum = 0;              // ReLU
                conv_out[t*F + f] = sum;
                if (sum > maxv) maxv = sum;
            }
            pooled[f] = maxv;                       // global max pooling
        }

        // fc
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++)
                sum += pooled[f] * fc_W[f*C + c];
            logits[c] = sum;
        }

        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```