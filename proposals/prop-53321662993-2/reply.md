```hypothesis
Family: label-cnn1d (1D convolutional net with global average pooling).  
Why: The anomaly types (spike, level shift, frequency change) are local or global temporal patterns in a 64-sample sequence. A small 1D CNN with a few filters can detect these patterns with translation invariance, while global average pooling summarizes the whole window. This should outperform the per-position linear model (label-linear) at similar inference cost because the convolution shares weights across time.  
Failure signal: If dev accuracy does not exceed 0.975 (label-linear's best ~0.9695) or inference cost exceeds 60k instructions/item, the family is not an improvement.
```

```python
"""label-cnn1d: 1D CNN with global average pooling for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score normalization -> Conv1D (F=8, K=3, padding=1) -> ReLU ->
GlobalAveragePool -> Linear (C=2). Trained with Adam (lr=3e-3, L2=1e-4). Deterministic seed=1."""
import json, math, struct, sys

import numpy as np

F = 8          # number of filters
K = 3          # kernel size
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x434E4E31  # 'CNN1'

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
    C = card["classes"]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # per-position normalization (z-score)
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = ((X.astype(np.float32) - mu) / sd)  # (n, d)

    # He init for conv (ReLU), Xavier for fc
    conv_w = (rng.normal(0, math.sqrt(2.0 / K), (F, K)).astype(np.float32))
    conv_b = np.zeros(F, np.float32)
    fc_w = (rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32))
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def conv_forward(x):  # x: (B, d) -> (B, d, F)
        B = x.shape[0]
        out = np.zeros((B, d, F), np.float32)
        pad = K // 2
        x_pad = np.pad(x, ((0,0), (pad, pad)), mode='constant')  # (B, d+2)
        for f in range(F):
            for k in range(K):
                out[:, :, f] += x_pad[:, k:k+d] * conv_w[f, k]
            out[:, :, f] += conv_b[f]
        return out

    def pool_forward(h):  # h: (B, d, F) -> (B, F)
        return h.mean(axis=1)

    def fc_forward(p):  # p: (B, F) -> (B, C)
        return p @ fc_w + fc_b

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = Xn[idx], y[idx]
            # forward
            h = conv_forward(xb)          # (B, d, F)
            h_relu = np.maximum(h, 0)
            p = pool_forward(h_relu)      # (B, F)
            logits = fc_forward(p)        # (B, C)
            # backward
            g_logits = softmax_grad(logits, yb)  # (B, C)
            g_fc_w = p.T @ g_logits + L2 * fc_w
            g_fc_b = g_logits.sum(axis=0)
            g_p = g_logits @ fc_w.T       # (B, F)
            g_h = (g_p[:, None, :] / d) * (h > 0)  # (B, d, F)
            g_conv_w = np.zeros_like(conv_w)
            g_conv_b = np.zeros_like(conv_b)
            x_pad = np.pad(xb, ((0,0), (K//2, K//2)), mode='constant')
            for f in range(F):
                for k in range(K):
                    g_conv_w[f, k] = (x_pad[:, k:k+d] * g_h[:, :, f]).sum()
                g_conv_b[f] = g_h[:, :, f].sum()
            g_conv_w += L2 * conv_w

            grads = [g_conv_w, g_conv_b, g_fc_w, g_fc_b]
            t += 1
            for i, (param, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights.bin
    # layout: magic, d, C, F, K; mu[d], sd[d]; conv_w[F][K], conv_b[F], fc_w[F][C], fc_b[C]
    header = struct.pack("<5i", MAGIC, d, C, F, K)
    body = mu.tobytes() + sd.tobytes() + conv_w.tobytes() + conv_b.tobytes() + fc_w.tobytes() + fc_b.tobytes()
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer.c: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1). */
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (d != 64 || C != 2 || F != 8 || K != 3) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 20 + (size_t)d * 2 * 4 + (size_t)F * K * 4 + (size_t)F * 4 + (size_t)F * C * 4 + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *conv_w = sd + d;
    const float *conv_b = conv_w + (size_t)F * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + (size_t)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pool_out = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            xn[j] = (xi[j] - mu[j]) / sd[j];
        }

        // conv1d with padding=1 (K=3)
        int pad = K / 2;
        for (int f = 0; f < F; f++) {
            float b = conv_b[f];
            for (int j = 0; j < d; j++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - pad;
                    float val = (idx >= 0 && idx < d) ? xn[idx] : 0.0f;
                    sum += val * conv_w[f * K + kk];
                }
                conv_out[j * F + f] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int j = 0; j < d; j++) sum += conv_out[j * F + f];
            pool_out[f] = sum / d;
        }

        // fc
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) sum += pool_out[f] * fc_w[f * C + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(wbuf); free(x); free(xn); free(conv_out); free(pool_out); free(logits);
    return 0;
}
```