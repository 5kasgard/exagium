```hypothesis
Family: label-cnn1d (1D CNN with global max pooling). Anomalies are local temporal patterns (spike, level shift, frequency change) that a small convolutional front-end captures better than per-byte linear features. With 8 filters of kernel 5, ReLU, global max pooling, and a 2-class linear head, the model adds ~2400 FLOPs/item (still tiny) and should exceed label-linear accuracy on dev. Failure: dev accuracy does not improve by ≥0.5% absolute over label-linear.
```
```python
"""label-cnn1d: 1D CNN (kernel 5, 8 filters) + global max pool + linear head for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy+stdlib only.
Weights format (little-endian):
  uint32 magic=0x434E4E31, d=64, k=5, F=8, C=2
  float32 mean[d], std[d]
  float32 W_conv[F][k], b_conv[F]
  float32 W_fc[F][C], b_fc[C]"""
import json, math, struct, sys
import numpy as np

SEED = 1
LR, L2, BATCH, EPOCHS = 1e-3, 1e-5, 64, 30
K, F, C = 5, 8, 2  # kernel, filters, classes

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
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]
    rng = np.random.default_rng(SEED)

    # per-position z-scoring
    X = X_bytes.astype(np.float32)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X = (X - mean) / std  # (n, d)

    # Xavier init
    W_conv = (rng.normal(0, math.sqrt(2.0 / (K * 1)), (F, K)).astype(np.float32))  # (F, K)
    b_conv = np.zeros(F, np.float32)
    W_fc = (rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32))
    b_fc = np.zeros(C, np.float32)

    # Adam state
    params = [W_conv, b_conv, W_fc, b_fc]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    def forward(x):
        # x: (B, d)
        B = x.shape[0]
        # conv1d: (B, d) -> (B, d-K+1, F)
        out_len = d - K + 1
        conv_out = np.zeros((B, out_len, F), np.float32)
        for f in range(F):
            for i in range(K):
                conv_out[:, :, f] += x[:, i:i+out_len] * W_conv[f, i]
            conv_out[:, :, f] += b_conv[f]
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # global max pool over time -> (B, F)
        pooled = conv_out.max(axis=1)
        # fc
        logits = pooled @ W_fc + b_fc  # (B, C)
        return logits, pooled, conv_out

    def loss_grad(logits, y_batch):
        # softmax cross-entropy gradient
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), y_batch] -= 1.0
        probs /= B
        return probs.astype(np.float32)  # (B, C)

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            logits, pooled, conv_out = forward(xb)
            g_logits = loss_grad(logits, yb)  # (B, C)

            # fc gradients
            g_W_fc = pooled.T @ g_logits + L2 * W_fc
            g_b_fc = g_logits.sum(axis=0)
            g_pooled = g_logits @ W_fc.T  # (B, F)

            # ReLU grad
            g_conv_out = np.zeros_like(conv_out)
            # max pool gradient: route to argmax positions
            argmax = conv_out.argmax(axis=1)  # (B, F)
            for b in range(len(idx)):
                for f in range(F):
                    g_conv_out[b, argmax[b, f], f] = g_pooled[b, f]

            # conv gradients
            g_W_conv = np.zeros_like(W_conv)
            g_b_conv = np.zeros_like(b_conv)
            for f in range(F):
                for i in range(K):
                    g_W_conv[f, i] = np.sum(xb[:, i:i+out_len] * g_conv_out[:, :, f]) + L2 * W_conv[f, i]
                g_b_conv[f] = g_conv_out[:, :, f].sum()

            grads = [g_W_conv, g_b_conv, g_W_fc, g_b_fc]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # pack weights
    out = struct.pack("<5I", 0x434E4E31, d, K, F, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_fc.astype("<f4").tobytes()
    out += b_fc.astype("<f4").tobytes()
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
    unsigned char *wb = slurp(argv[1], &nw);
    uint32_t *hd = (uint32_t *)wb;
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (d != 64 || K != 5 || F != 8 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 20 + (size_t)d*2*4 + (size_t)F*K*4 + (size_t)F*4 + (size_t)F*C*4 + (size_t)C*4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(wb + 20);
    const float *std  = mean + d;
    const float *Wc   = std + d;
    const float *bc   = Wc + F*K;
    const float *Wf   = bc + F;
    const float *bf   = Wf + F*C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *in_f = malloc(d * sizeof(float));
    float *conv_out = malloc((d-K+1) * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) in_f[j] = (xi[j] - mean[j]) / std[j];

        // conv1d + ReLU
        int out_len = d - K + 1;
        for (int f = 0; f < F; f++) {
            for (int t = 0; t < out_len; t++) {
                float sum = bc[f];
                for (int kk = 0; kk < K; kk++) sum += in_f[t+kk] * Wc[f*K + kk];
                conv_out[f*out_len + t] = sum > 0 ? sum : 0;
            }
        }
        // global max pool
        for (int f = 0; f < F; f++) {
            float mx = conv_out[f*out_len];
            for (int t = 1; t < out_len; t++) {
                float v = conv_out[f*out_len + t];
                if (v > mx) mx = v;
            }
            pooled[f] = mx;
        }
        // fc
        for (int c = 0; c < C; c++) {
            float sum = bf[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * Wf[f*C + c];
            logits[c] = sum;
        }
        // argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```