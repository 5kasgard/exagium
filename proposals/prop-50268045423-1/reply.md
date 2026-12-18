```hypothesis
Family: label-conv1d. A tiny 1D CNN (8 filters, kernel 3, global average pooling, linear head) captures local temporal patterns (spikes, level shifts, frequency changes) that a per-position linear model misses. With only ~50 parameters it should be faster than label-linear at inference. If dev accuracy does not exceed label-linear, the hypothesis fails.
```
```python
"""label-conv1d: 1D CNN for anomaly detection on 64-byte windows.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Weights format (little-endian):
  uint32 magic=0x434F4E56 ('CONV')
  int32 d=64, C=2, F=8, K=3
  float32 conv_w[F][K]   (8*3)
  float32 conv_b[F]      (8)
  float32 fc_w[F][C]     (8*2)
  float32 fc_b[C]        (2)
Total 16 + 4*50 = 216 bytes.
"""
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, EPOCHS = 1, 1e-3, 1e-4, 64, 30
F, K = 8, 3  # filters, kernel size
D, C = 64, 2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == D and card["classes"] == C
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Normalize to [-1, 1]
    Xf = (X.astype(np.float32) - 127.5) / 127.5  # (n, D)

    rng = np.random.default_rng(SEED)
    # He init for conv
    conv_w = (rng.normal(0, math.sqrt(2.0 / K), (F, K)).astype(np.float32))
    conv_b = np.zeros(F, np.float32)
    fc_w = (rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32))
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(x):
        # x: (B, D)
        B = x.shape[0]
        # Conv1D valid then pad to same length (D) with zeros on both sides? We'll do valid and pool over valid positions.
        # Output length = D - K + 1 = 62. Global average pool over 62 positions.
        # Compute conv manually for small size.
        conv_out = np.zeros((B, F, D - K + 1), np.float32)
        for f in range(F):
            for k in range(K):
                conv_out[:, f, :] += x[:, k:k + D - K + 1] * conv_w[f, k]
            conv_out[:, f, :] += conv_b[f]
        h = np.maximum(conv_out, 0)  # ReLU
        pool = h.mean(axis=2)        # (B, F)
        logits = pool @ fc_w + fc_b  # (B, C)
        return logits, pool, h

    def backward(x, y, logits, pool, h):
        B = x.shape[0]
        # Softmax cross-entropy gradient
        max_log = logits.max(axis=1, keepdims=True)
        exp_log = np.exp(logits - max_log)
        probs = exp_log / exp_log.sum(axis=1, keepdims=True)
        probs[np.arange(B), y] -= 1.0
        probs /= B  # (B, C)

        # fc gradients
        g_fc_w = pool.T @ probs + L2 * fc_w
        g_fc_b = probs.sum(axis=0)
        g_pool = probs @ fc_w.T  # (B, F)

        # ReLU gradient
        g_h = g_pool[:, :, None] * (h > 0)  # (B, F, 62)

        # conv gradients
        g_conv_w = np.zeros_like(conv_w)
        g_conv_b = np.zeros_like(conv_b)
        for f in range(F):
            g_conv_b[f] = g_h[:, f, :].sum()
            for k in range(K):
                g_conv_w[f, k] = (x[:, k:k + D - K + 1] * g_h[:, f, :]).sum() + L2 * conv_w[f, k]
        return [g_conv_w, g_conv_b, g_fc_w, g_fc_b]

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = Xf[idx], y[idx]
            logits, pool, h = forward(xb)
            grads = backward(xb, yb, logits, pool, h)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    magic = 0x434F4E56
    out = struct.pack("<5i", magic, D, C, F, K)
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights format: magic, d, C, F, K; conv_w[F][K], conv_b[F], fc_w[F][C], fc_b[C] (all float32 LE). */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = (int32_t)hd[1], C = (int32_t)hd[2], F = (int32_t)hd[3], K = (int32_t)hd[4];
    if (d != 64 || C != 2 || F != 8 || K != 3) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20 + 4L * (F*K + F + F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *conv_w = (const float *)(hd + 5);
    const float *conv_b = conv_w + F*K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + F*C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(F * (d - K + 1) * sizeof(float));  // conv output (ReLU)
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize to [-1,1]
        float xf[64];
        for (int j = 0; j < d; j++) xf[j] = (xi[j] - 127.5f) / 127.5f;

        // Conv1D valid (output length 62)
        int out_len = d - K + 1;
        for (int f = 0; f < F; f++) {
            float bias = conv_b[f];
            for (int t = 0; t < out_len; t++) {
                float sum = bias;
                for (int kk = 0; kk < K; kk++) sum += xf[t + kk] * conv_w[f*K + kk];
                h[f*out_len + t] = sum > 0 ? sum : 0;  // ReLU
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int t = 0; t < out_len; t++) sum += h[f*out_len + t];
            pool[f] = sum / out_len;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) sum += pool[f] * fc_w[f*C + c];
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