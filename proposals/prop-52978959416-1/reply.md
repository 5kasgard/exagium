```hypothesis
Family: label-cnn1d (1D convolution + global max pooling + linear). The anomalies are local (spike, level shift, frequency change) so a small shift-invariant convolution with max pooling should detect them better than a linear model. The model uses 4 filters of kernel size 3, global max pooling, and a 4→2 linear layer. It adds only ~2000 FLOPs/item. If dev accuracy does not exceed label-linear by >0.5%, the family is not justified.
```
```python
"""label-cnn1d: 1D CNN with global max pooling for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: input 64 bytes -> normalize (global mean/std) -> conv1d(4 filters, kernel=3, stride=1, no padding) -> ReLU -> global max pool -> linear(4->2) -> logits.
Exported weights: magic 0x434E4E31, d=64, F=4, K=3, C=2; float32 mean, std; conv_w[F][K], conv_b[F]; lin_w[F][C], lin_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
FILTERS = 4
KERNEL = 3
BATCH = 64
EPOCHS = 50
LR = 1e-3
L2 = 1e-5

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
    assert d == 64

    rng = np.random.default_rng(SEED)

    # Global normalization
    Xf = X.astype(np.float32)
    mean = Xf.mean()
    std = Xf.std() or 1.0
    Xn = (Xf - mean) / std  # (n, 64)

    # Parameters
    # conv: (F, K)
    scale = math.sqrt(2.0 / KERNEL)
    conv_w = (rng.normal(0, scale, (FILTERS, KERNEL))).astype(np.float32)
    conv_b = np.zeros(FILTERS, np.float32)
    # linear: (F, C)
    scale2 = math.sqrt(2.0 / FILTERS)
    lin_w = (rng.normal(0, scale2, (FILTERS, card["classes"]))).astype(np.float32)
    lin_b = np.zeros(card["classes"], np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    def forward(Xb):
        # Xb: (B, 64)
        B = Xb.shape[0]
        # conv -> (B, 62, F)
        conv_out = np.zeros((B, 62, FILTERS), np.float32)
        for f in range(FILTERS):
            for k in range(KERNEL):
                conv_out[:, :, f] += Xb[:, k:k+62] * conv_w[f, k]
            conv_out[:, :, f] += conv_b[f]
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # global max pool -> (B, F)
        pooled = conv_out.max(axis=1)
        # linear
        logits = pooled @ lin_w + lin_b
        return logits, pooled, conv_out

    def loss_grad(logits, yb):
        # softmax cross-entropy gradient
        B = logits.shape[0]
        max_log = logits.max(axis=1, keepdims=True)
        exp_log = np.exp(logits - max_log)
        probs = exp_log / exp_log.sum(axis=1, keepdims=True)
        probs[np.arange(B), yb] -= 1.0
        probs /= B
        return probs  # (B, C)

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = Xn[idx], y[idx]
            logits, pooled, conv_out = forward(Xb)
            g_logits = loss_grad(logits, yb)  # (B, C)

            # linear grads
            g_lin_w = pooled.T @ g_logits + L2 * lin_w
            g_lin_b = g_logits.sum(axis=0)

            # pooled grad
            g_pooled = g_logits @ lin_w.T  # (B, F)

            # max pool grad: pass gradient only to max positions
            g_conv_out = np.zeros_like(conv_out)
            for b in range(len(idx)):
                for f in range(FILTERS):
                    max_pos = np.argmax(conv_out[b, :, f])
                    if conv_out[b, max_pos, f] > 0:  # ReLU was active
                        g_conv_out[b, max_pos, f] = g_pooled[b, f]

            # ReLU grad already applied by masking above (since we only pass where conv_out>0)

            # conv grads
            g_conv_w = np.zeros_like(conv_w)
            g_conv_b = np.zeros_like(conv_b)
            for f in range(FILTERS):
                g_conv_b[f] = g_conv_out[:, :, f].sum()
                for k in range(KERNEL):
                    g_conv_w[f, k] = (g_conv_out[:, :, f] * Xb[:, k:k+62]).sum()
            g_conv_w += L2 * conv_w

            grads = [g_conv_w, g_conv_b, g_lin_w, g_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Export
    # magic, d, F, K, C
    hdr = struct.pack("<5i", 0x434E4E31, d, FILTERS, KERNEL, card["classes"])
    body = struct.pack("<2f", mean, std)
    body += conv_w.astype("<f4").tobytes()
    body += conv_b.astype("<f4").tobytes()
    body += lin_w.astype("<f4").tobytes()
    body += lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(hdr + body)

if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: 1 byte class (0/1). */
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 4 || K != 3 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 20 + 2*4 + (size_t)F*K*4 + (size_t)F*4 + (size_t)F*C*4 + (size_t)C*4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 5);
    float mean = ptr[0], std = ptr[1]; ptr += 2;
    const float *conv_w = ptr; ptr += F * K;
    const float *conv_b = ptr; ptr += F;
    const float *lin_w = ptr; ptr += F * C;
    const float *lin_b = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float conv_out[62][4];
    float pooled[4];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize and compute conv
        for (int f = 0; f < F; f++) {
            float b = conv_b[f];
            for (int t = 0; t < 62; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    float xn = (xi[t + kk] - mean) / std;
                    sum += xn * conv_w[f * K + kk];
                }
                conv_out[t][f] = sum > 0 ? sum : 0;
            }
        }
        // Global max pool
        for (int f = 0; f < F; f++) {
            float m = conv_out[0][f];
            for (int t = 1; t < 62; t++) if (conv_out[t][f] > m) m = conv_out[t][f];
            pooled[f] = m;
        }
        // Linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * lin_w[f * C + c];
            logits[c] = sum;
        }
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```