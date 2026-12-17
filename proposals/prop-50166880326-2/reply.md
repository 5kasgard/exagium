```hypothesis
Family: label-conv1d (tiny 1D CNN with global average pooling). Why: anomalies are local temporal patterns (spikes, frequency shifts) in smooth sinusoids; a width-7 conv with 4 filters captures these translation-invariantly, while global pooling yields a 4-dim summary for a final linear layer. This adds only ~2K ops/item vs ~1K for label-linear. Failure: dev accuracy ≤ label-linear or instructions/item > 2× label-linear.
```
```python
"""label-conv1d: tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: input(64,1) -> Conv1d(4 filters, kernel=7, pad=same) -> ReLU -> GlobalAvgPool -> Linear(2) -> Softmax.
Deterministic (seed=1), Adam lr=1e-3, batch=32, epochs=50. Exports: magic 0x434E5631, d, C_out, K, C; float32 conv_w[C_out][K], conv_b[C_out], fc_w[C_out][C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, BATCH, EPOCHS = 1e-3, 32, 50
C_OUT, K = 4, 7  # 4 filters, kernel size 7
PAD = K // 2     # same padding

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]  # 64
    C = card["classes"]         # 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Normalize bytes to [-1, 1] globally
    Xf = (X.astype(np.float32) - 127.5) / 127.5  # (n, d)
    Xf = Xf[:, :, None]  # (n, d, 1)

    rng = np.random.default_rng(SEED)
    # He init for conv (fan_in = K * 1)
    conv_w = (rng.normal(0, math.sqrt(2.0 / K), (C_OUT, K)).astype(np.float32))
    conv_b = np.zeros(C_OUT, np.float32)
    # Xavier for fc (fan_in = C_OUT)
    fc_w = (rng.normal(0, math.sqrt(2.0 / C_OUT), (C_OUT, C)).astype(np.float32))
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(x):
        # x: (n, d, 1)
        # conv1d same padding
        n, d, _ = x.shape
        pad_x = np.pad(x, ((0,0), (PAD, PAD), (0,0)), mode='constant')
        conv_out = np.zeros((n, d, C_OUT), np.float32)
        for f in range(C_OUT):
            for k in range(K):
                conv_out[:, :, f] += pad_x[:, k:k+d, 0] * conv_w[f, k]
            conv_out[:, :, f] += conv_b[f]
        relu = np.maximum(conv_out, 0)
        pool = relu.mean(axis=1)  # (n, C_OUT)
        logits = pool @ fc_w + fc_b  # (n, C)
        return conv_out, relu, pool, logits

    def softmax_ce_grad(logits, y):
        # logits: (n, C), y: (n,)
        max_l = logits.max(axis=1, keepdims=True)
        exp_l = np.exp(logits - max_l)
        probs = exp_l / exp_l.sum(axis=1, keepdims=True)
        probs[np.arange(len(y)), y] -= 1.0
        return probs / len(y)  # (n, C)

    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = Xf[idx], y[idx]
            conv_out, relu, pool, logits = forward(xb)
            g_logits = softmax_ce_grad(logits, yb)  # (b, C)
            # fc grads
            g_fc_w = pool.T @ g_logits  # (C_OUT, C)
            g_fc_b = g_logits.sum(axis=0)  # (C,)
            # pool grad
            g_pool = g_logits @ fc_w.T  # (b, C_OUT)
            # relu grad
            g_relu = g_pool[:, None, :] / d  # (b, 1, C_OUT) broadcast over time
            g_relu = g_relu * (relu > 0)  # (b, d, C_OUT)
            # conv grads
            g_conv_w = np.zeros_like(conv_w)
            g_conv_b = np.zeros_like(conv_b)
            pad_xb = np.pad(xb, ((0,0), (PAD, PAD), (0,0)), mode='constant')
            for f in range(C_OUT):
                for k in range(K):
                    g_conv_w[f, k] = (pad_xb[:, k:k+d, 0] * g_relu[:, :, f]).sum()
                g_conv_b[f] = g_relu[:, :, f].sum()
            grads = [g_conv_w, g_conv_b, g_fc_w, g_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Final forward to get stats (optional)
    _, _, _, logits = forward(Xf)
    preds = logits.argmax(axis=1)
    acc = (preds == y).mean()
    print(f"train acc: {acc:.4f}", file=sys.stderr)

    # Export weights
    magic = 0x434E5631  # 'CNV1'
    hdr = struct.pack("<5i", magic, d, C_OUT, K, C)
    body = (conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            fc_w.astype("<f4").tobytes() +
            fc_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(hdr + body)

if __name__ == "__main__":
    main()
```
```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0/1). */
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
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C_OUT = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || C_OUT != 4 || K != 7 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int PAD = K / 2;
    long expected = 20L + 4L * (C_OUT * K + C_OUT + C_OUT * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *conv_w = p; p += C_OUT * K;
    const float *conv_b = p; p += C_OUT;
    const float *fc_w = p; p += C_OUT * C;
    const float *fc_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float pool[4], logits[2];
    unsigned char inbuf[64 + 2*PAD];
    float conv_out[64][4];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize to [-1,1] and pad
        for (int j = 0; j < PAD; j++) inbuf[j] = 0;
        for (int j = 0; j < d; j++) inbuf[PAD + j] = (unsigned char)((xi[j] - 127.5f) / 127.5f * 127.5f + 127.5f); // keep as float computation below
        // Actually compute directly in float to avoid round-trip
        float xf[64];
        for (int j = 0; j < d; j++) xf[j] = (xi[j] - 127.5f) / 127.5f;

        // Conv1d same padding
        for (int t = 0; t < d; t++) {
            for (int f = 0; f < C_OUT; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - PAD;
                    float val = (idx >= 0 && idx < d) ? xf[idx] : 0.0f;
                    sum += val * conv_w[f * K + kk];
                }
                conv_out[t][f] = sum > 0.0f ? sum : 0.0f; // ReLU fused
            }
        }

        // Global average pool
        for (int f = 0; f < C_OUT; f++) {
            float sum = 0.0f;
            for (int t = 0; t < d; t++) sum += conv_out[t][f];
            pool[f] = sum / d;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < C_OUT; f++) sum += pool[f] * fc_w[f * C + c];
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```