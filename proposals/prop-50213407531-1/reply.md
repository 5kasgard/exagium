```hypothesis
Family: label-cnn1d (1D CNN with 4 filters, kernel=3, global avg pooling, linear head).  
Why: Anomalies are local temporal patterns (spike, level shift, frequency change) that convolutions detect better than per-byte linear weights. The model has ~26 params (vs 64*256 for label-linear) so inference is cheaper.  
Failure signal: dev accuracy not > label-linear +0.5% or inference cost > 2x label-linear.
```

```python
"""label-cnn1d: tiny 1D CNN for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: input (64,) -> norm -> Conv1D(4 filters, kernel=3, stride=1, no pad) -> ReLU -> GlobalAvgPool -> Linear(2) -> logits.
Exported weights: magic 0x434E4E31, d=64, F=4, K=3, C=2; float32 conv_w[F][K], conv_b[F], fc_w[F][C], fc_b[C]."""
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
F, K, C = 4, 3, 2  # filters, kernel, classes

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
    assert d == 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # normalize to [-1, 1]
    Xf = (X.astype(np.float32) - 127.5) / 127.5  # (n, 64)

    rng = np.random.default_rng(SEED)
    # He init for conv
    conv_w = (rng.normal(0, math.sqrt(2.0 / K), (F, K)).astype(np.float32))
    conv_b = np.zeros(F, np.float32)
    fc_w = (rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32))
    fc_b = np.zeros(C, np.float32)
    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(xb):
        # xb: (B, 64)
        B = xb.shape[0]
        # conv: (B, 62, F)
        conv_out = np.zeros((B, 62, F), np.float32)
        for f in range(F):
            for k in range(K):
                conv_out[:, :, f] += xb[:, k:k+62] * conv_w[f, k]
        conv_out += conv_b
        h = np.maximum(conv_out, 0)  # ReLU
        # global avg pool over time -> (B, F)
        pooled = h.mean(axis=1)
        # fc
        logits = pooled @ fc_w + fc_b
        return logits, pooled, h, conv_out

    def loss_grad(logits, yb):
        # cross-entropy gradient wrt logits
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), yb] -= 1.0
        return probs / B

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = Xf[idx], y[idx]
            logits, pooled, h, conv_out = forward(xb)
            g_logits = loss_grad(logits, yb)  # (B, C)
            # fc grads
            g_fc_w = pooled.T @ g_logits + L2 * fc_w
            g_fc_b = g_logits.sum(axis=0)
            # back to pooled
            g_pooled = g_logits @ fc_w.T  # (B, F)
            # back through global avg pool
            g_h = g_pooled[:, None, :] / 62.0  # (B, 1, F) -> broadcast to (B, 62, F)
            # ReLU grad
            g_h[h <= 0] = 0.0
            # conv grads
            g_conv_w = np.zeros_like(conv_w)
            g_conv_b = g_h.sum(axis=(0,1))
            for f in range(F):
                for k in range(K):
                    g_conv_w[f, k] = (xb[:, k:k+62] * g_h[:, :, f]).sum() + L2 * conv_w[f, k]
            grads = [g_conv_w, g_conv_b, g_fc_w, g_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    out = struct.pack("<5i", 0x434E4E31, d, F, K, C)
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 4 || K != 3 || C != 2) { fprintf(stderr, "unexpected arch\n"); return 3; }
    size_t expected = 20 + 4L*(F*K + F + F*C + C);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }
    const float *p = (const float *)(hd + 5);
    const float *conv_w = p; p += F*K;
    const float *conv_b = p; p += F;
    const float *fc_w = p; p += F*C;
    const float *fc_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float pooled[4], h[62][4], logits[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        // normalize to [-1,1]
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (xi[j] - 127.5f) / 127.5f;
        // conv + ReLU
        for (int t = 0; t < 62; t++) {
            for (int f = 0; f < F; f++) {
                float acc = conv_b[f];
                for (int kk = 0; kk < K; kk++) acc += xf[t+kk] * conv_w[f*K + kk];
                h[t][f] = acc > 0.0f ? acc : 0.0f;
            }
        }
        // global avg pool
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int t = 0; t < 62; t++) sum += h[t][f];
            pooled[f] = sum / 62.0f;
        }
        // fc
        for (int c = 0; c < C; c++) {
            float acc = fc_b[c];
            for (int f = 0; f < F; f++) acc += pooled[f] * fc_w[f*C + c];
            logits[c] = acc;
        }
        // argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```