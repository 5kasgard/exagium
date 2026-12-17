```hypothesis
The anomaly task injects spikes, level shifts, and frequency changes into 64-sample sinusoids. A linear per-position model cannot capture local temporal patterns (e.g., a spike's sharp derivative or a frequency change's altered period). A tiny 1D CNN (8 filters, kernel 5) learns shift-invariant detectors for such patterns, then max-pools over time. At ~2.5k FLOPs/item it should beat label-linear on dev accuracy; if it does not improve by ≥1% absolute, the family is not justified.
```

```python
"""label-conv1d: tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy only.
Architecture: per-position z-score -> 1D conv (8 filters, kernel 5, stride 1, same pad) -> ReLU -> global max pool -> linear (8->2).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights format (little-endian):
  uint32 magic 0x434F4E56 ('CONV')
  int32 d, F, K, C          (d=64, F=8, K=5, C=2)
  float32 mean[d], std[d]
  float32 W_conv[F][K], b_conv[F]
  float32 W_lin[F][C], b_lin[C]
"""
import json, math, struct, sys

import numpy as np

F, K, SEED = 8, 5, 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100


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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # per-position z-score
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = ((X.astype(np.float32) - mu) / sd).astype(np.float32)  # (n, d)

    # He init for conv (fan_in = K), Xavier for linear
    W_conv = (rng.normal(0, math.sqrt(2.0 / K), (F, K)).astype(np.float32))
    b_conv = np.zeros(F, np.float32)
    W_lin = (rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32))
    b_lin = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(xb):
        # xb: (B, d)
        B = xb.shape[0]
        # conv: (B, d, F)
        conv_out = np.zeros((B, d, F), np.float32)
        for f in range(F):
            for k in range(K):
                idx = (np.arange(d) + k - K // 2) % d  # same padding (circular)
                conv_out[:, :, f] += xb[:, idx][:, :, None] * W_conv[f, k]
        conv_out += b_conv
        h = np.maximum(conv_out, 0)  # ReLU
        # global max pool over time -> (B, F)
        pooled = h.max(axis=1)
        # linear
        logits = pooled @ W_lin + b_lin
        return logits, pooled, h

    def backward(xb, yy, logits, pooled, h):
        B = xb.shape[0]
        # softmax gradient
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(B), yy] -= 1.0
        grad_logits = probs / B

        # linear grads
        grad_W_lin = pooled.T @ grad_logits + L2 * W_lin
        grad_b_lin = grad_logits.sum(axis=0)

        # pooled grad
        grad_pooled = grad_logits @ W_lin.T

        # max pool grad: route to max positions
        grad_h = np.zeros_like(h)
        for f in range(F):
            max_idx = h[:, :, f].argmax(axis=1)
            grad_h[np.arange(B), max_idx, f] = grad_pooled[:, f]

        # ReLU grad
        grad_h[h <= 0] = 0

        # conv grads
        grad_W_conv = np.zeros_like(W_conv)
        grad_b_conv = np.zeros_like(b_conv)
        for f in range(F):
            for k in range(K):
                idx = (np.arange(d) + k - K // 2) % d
                grad_W_conv[f, k] = (xb[:, idx][:, None] * grad_h[:, :, f]).sum()
                # L2
                grad_W_conv[f, k] += L2 * W_conv[f, k]
            grad_b_conv[f] = grad_h[:, :, f].sum()
        return [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yy = Xn[idx], y[idx]
            logits, pooled, h = forward(xb)
            grads = backward(xb, yy, logits, pooled, h)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    out = struct.pack("<5i", 0x434F4E56, d, F, K, C)
    out += mu.tobytes() + sd.tobytes()
    out += W_conv.tobytes() + b_conv.tobytes()
    out += W_lin.tobytes() + b_lin.tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output record: 1 byte class (0 or 1).
 * Weights layout (little-endian):
 *   uint32 magic 0x434F4E56
 *   int32 d, F, K, C
 *   float32 mean[d], std[d]
 *   float32 W_conv[F][K], b_conv[F]
 *   float32 W_lin[F][C], b_lin[C]
 */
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
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = (int)hd[1], F = (int)hd[2], K = (int)hd[3], C = (int)hd[4];
    if (d != 64 || F != 8 || K != 5 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }

    size_t expected = 20 + 4L * (2L * d + (long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + (long)F * K;
    const float *W_lin = b_conv + F;
    const float *b_lin = W_lin + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *xn = malloc(d * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            xn[j] = (xi[j] - mean[j]) / std[j];
        }

        // convolution + ReLU
        int half = K / 2;
        for (int f = 0; f < F; f++) {
            const float *wf = W_conv + f * K;
            float bf = b_conv[f];
            for (int t = 0; t < d; t++) {
                float acc = bf;
                for (int kk = 0; kk < K; kk++) {
                    int idx = (t + kk - half) % d;
                    if (idx < 0) idx += d;
                    acc += xn[idx] * wf[kk];
                }
                conv_out[t * F + f] = acc > 0 ? acc : 0;
            }
        }

        // global max pool
        for (int f = 0; f < F; f++) {
            float mx = -1e30;
            for (int t = 0; t < d; t++) {
                float v = conv_out[t * F + f];
                if (v > mx) mx = v;
            }
            pooled[f] = mx;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float acc = b_lin[c];
            for (int f = 0; f < F; f++) {
                acc += pooled[f] * W_lin[f * C + c];
            }
            logits[c] = acc;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```