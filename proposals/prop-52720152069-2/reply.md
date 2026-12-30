```hypothesis
Family: label-tinycnn. A 1D CNN with per-position normalization, 16 filters of kernel 5, ReLU, global max pooling, and a linear head. Anomalies (spikes, level shifts, frequency changes) are local temporal patterns that independent per-byte features miss; a tiny convolutional front-end captures them with minimal parameters (~300) and latency. If dev accuracy does not exceed label-linear by ≥1 pp, the inductive bias is wrong for this signal.
```
```python
"""label-tinycnn: tiny 1D CNN for fixed-size byte windows (anomaly detection).
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Weights format (little-endian):
  int32 magic=0x434E4954 ('TINC'), d, n_filters, kernel_size, C
  float32 mean[d], std[d]
  float32 conv_w[n_filters][kernel_size], conv_b[n_filters]
  float32 lin_w[n_filters][C], lin_b[C]
Deterministic (seed=1), single-thread, numpy only."""
import json, math, struct, sys
import numpy as np

N_FILTERS, KERNEL, SEED = 16, 5, 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1e-3, 1e-4, 64, 600000, 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]; C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Per-position normalization
    Xf = X.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0) + 1e-6
    Xn = (Xf - mean) / std

    rng = np.random.default_rng(SEED)
    # Conv weights: [n_filters, kernel]
    fan_in = KERNEL
    conv_w = (rng.uniform(-1, 1, (N_FILTERS, KERNEL)) * math.sqrt(6.0 / fan_in)).astype(np.float32)
    conv_b = np.zeros(N_FILTERS, np.float32)
    # Linear weights: [n_filters, C]
    lin_w = (rng.uniform(-1, 1, (N_FILTERS, C)) * math.sqrt(6.0 / N_FILTERS)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def conv1d_valid(x, w, b):
        # x: [B, d], w: [F, K], b: [F] -> [B, F, d-K+1]
        B, d = x.shape; F, K = w.shape
        out_len = d - K + 1
        out = np.empty((B, F, out_len), np.float32)
        for f in range(F):
            for k in range(K):
                out[:, f, :] += x[:, k:k+out_len] * w[f, k]
        out += b[:, None]
        return out

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits); P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = Xn[idx]; yb = y[idx]
            # Forward
            h = conv1d_valid(xb, conv_w, conv_b)          # [B, F, L]
            h = np.maximum(h, 0)                          # ReLU
            h_pool = h.max(axis=2)                        # [B, F]
            logits = h_pool @ lin_w + lin_b                # [B, C]
            # Loss grad
            g = softmax_grad(logits, yb)                   # [B, C]
            # Backward linear
            grad_lin_w = h_pool.T @ g + L2 * lin_w
            grad_lin_b = g.sum(axis=0)
            # Backward pool (max)
            gh_pool = g @ lin_w.T                          # [B, F]
            # Backward ReLU
            gh = gh_pool[:, :, None] * (h > 0)             # [B, F, L]
            # Backward conv
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = gh.sum(axis=(0,2))
            B, F, L = gh.shape
            for f in range(F):
                for k in range(KERNEL):
                    grad_conv_w[f, k] = (xb[:, k:k+L] * gh[:, f, :]).sum() + L2 * conv_w[f, k]
            # Adam step
            grads = [grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export
    magic = 0x434E4954  # 'TINC'
    header = struct.pack("<5i", magic, d, N_FILTERS, KERNEL, C)
    body = (mean.astype("<f4").tobytes() +
            std.astype("<f4").tobytes() +
            conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            lin_w.astype("<f4").tobytes() +
            lin_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* label-tinycnn infer: ./infer weights.bin in.rec N
 * Input record: d bytes (d from weights). Output: one byte class (0 or 1). */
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
    uint32_t k = buf[*pos] | (buf[*pos+1]<<8) | (buf[*pos+2]<<16) | ((uint32_t)buf[*pos+3]<<24);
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
    if (nw < 20 || hd[0] != 0x434E4954) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d <= 0 || F <= 0 || K <= 0 || K > d || C <= 0 || C > 256) {
        fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 20
        + (size_t)d * 4 * 2                // mean, std
        + (size_t)F * K * 4                // conv_w
        + (size_t)F * 4                    // conv_b
        + (size_t)F * C * 4                // lin_w
        + (size_t)C * 4;                   // lin_b
    if ((size_t)nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (size_t)F * K;
    const float *lin_w  = conv_b + F;
    const float *lin_b  = lin_w  + (size_t)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *conv_out = malloc((d - K + 1) * F * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mean[j]) / std[j];

        // Conv1D valid + ReLU
        int L = d - K + 1;
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * K;
            float b = conv_b[f];
            for (int t = 0; t < L; t++) {
                float acc = b;
                for (int kk = 0; kk < K; kk++) acc += xn[t + kk] * w[kk];
                conv_out[f * L + t] = acc > 0 ? acc : 0;
            }
        }

        // Global max pool
        for (int f = 0; f < F; f++) {
            float m = conv_out[f * L];
            for (int t = 1; t < L; t++) {
                float v = conv_out[f * L + t];
                if (v > m) m = v;
            }
            pool[f] = m;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float acc = lin_b[c];
            for (int f = 0; f < F; f++) acc += pool[f] * lin_w[f * C + c];
            logits[c] = acc;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```