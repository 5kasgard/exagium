```hypothesis
Family: label-tcn (tiny 1D CNN). 8 filters of kernel 5 with ReLU + global max pooling capture local spike/shift/frequency anomalies better than per-byte linear model. Inference ~500 FLOPs/item. If dev accuracy doesn't exceed label-linear by >1%, the receptive field is too small for this signal.
```

```python
"""label-tcn: tiny 1D CNN for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score -> Conv1D(8 filters, kernel=5, pad=2) -> ReLU -> GlobalMaxPool -> Linear(2).
Deterministic (seed 1), single-thread, Adam lr=1e-3, L2=1e-4, batch=64, epochs=50.
Weights: magic 0x54434E31, d, F, K, C; float32 mean[d], std[d], W_conv[F][K], b_conv[F], W_lin[F][C], b_lin[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, EPOCHS = 1e-3, 1e-4, 64, 50
F, K = 8, 5          # filters, kernel size
PAD = K // 2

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
    assert d == 64 and C == 2

    # per-position z-score
    rng = np.random.default_rng(SEED)
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = ((X - mu) / sd).astype(np.float32)          # (n, d)

    # init weights
    W_conv = rng.normal(0, math.sqrt(2.0 / K), (F, K)).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    W_lin  = rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32)
    b_lin  = np.zeros(C, np.float32)

    # Adam state
    params = [W_conv, b_conv, W_lin, b_lin]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    n = Xn.shape[0]
    for ep in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]                               # (b, d)
            yy = y[idx]

            # forward
            # conv: (b, d, F)
            conv_out = np.zeros((len(idx), d, F), np.float32)
            for f in range(F):
                for k in range(K):
                    pos = k - PAD
                    if pos < 0:
                        conv_out[:, :d+pos, f] += x[:, -pos:] * W_conv[f, k]
                    elif pos > 0:
                        conv_out[:, pos:, f] += x[:, :-pos] * W_conv[f, k]
                    else:
                        conv_out[:, :, f] += x * W_conv[f, k]
            conv_out += b_conv
            h = np.maximum(conv_out, 0)               # ReLU
            pooled = h.max(axis=1)                    # (b, F)
            logits = pooled @ W_lin + b_lin           # (b, C)

            # softmax + cross-entropy grad
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = probs / len(yy)             # (b, C)

            # backward
            grad_W_lin = pooled.T @ grad_logits + L2 * W_lin
            grad_b_lin = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ W_lin.T       # (b, F)

            grad_h = np.zeros_like(h)
            # max pooling gradient: only max positions get gradient
            max_pos = h.argmax(axis=1)                # (b, F)
            for b_i in range(len(idx)):
                for f in range(F):
                    grad_h[b_i, max_pos[b_i, f], f] = grad_pooled[b_i, f]

            grad_conv = grad_h                        # ReLU already applied (grad_h zero where h<=0)
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = grad_conv.sum(axis=(0,1))
            for f in range(F):
                for k in range(K):
                    pos = k - PAD
                    if pos < 0:
                        grad_W_conv[f, k] = (grad_conv[:, :d+pos, f] * x[:, -pos:]).sum()
                    elif pos > 0:
                        grad_W_conv[f, k] = (grad_conv[:, pos:, f] * x[:, :-pos]).sum()
                    else:
                        grad_W_conv[f, k] = (grad_conv[:, :, f] * x).sum()
            grad_W_conv += L2 * W_conv

            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    magic = 0x54434E31  # TCN1
    out = struct.pack("<5i", magic, d, F, K, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-tcn infer: ./infer weights.bin in.rec N
 * 1D CNN: per-position z-score -> Conv1D(F=8,K=5,pad=2) -> ReLU -> GlobalMaxPool -> Linear(2).
 * Output: one byte class per record. */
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
    int32_t *hd = (int32_t*)wb;
    if (nw < 20 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 5 || C != 2) { fprintf(stderr, "unexpected architecture\n"); return 3; }
    int PAD = K/2;
    size_t expected = 20 + (size_t)d*4*2 + (size_t)F*K*4 + F*4 + (size_t)F*C*4 + C*4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *mean = (const float*)(hd + 5);
    const float *sd   = mean + d;
    const float *W_conv = sd + d;
    const float *b_conv = W_conv + (size_t)F*K;
    const float *W_lin  = b_conv + F;
    const float *b_lin  = W_lin + (size_t)F*C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *in_f = malloc(d * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) in_f[j] = (xi[j] - mean[j]) / sd[j];
        // conv + ReLU
        for (int f = 0; f < F; f++) {
            const float *wf = W_conv + f*K;
            float bf = b_conv[f];
            for (int t = 0; t < d; t++) {
                float sum = bf;
                for (int kk = 0; kk < K; kk++) {
                    int src = t + kk - PAD;
                    if (src >= 0 && src < d) sum += in_f[src] * wf[kk];
                }
                conv_out[t*F + f] = sum > 0 ? sum : 0;
            }
        }
        // global max pool
        for (int f = 0; f < F; f++) {
            float mx = -1e30f;
            for (int t = 0; t < d; t++) {
                float v = conv_out[t*F + f];
                if (v > mx) mx = v;
            }
            pooled[f] = mx;
        }
        // linear
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * W_lin[f*C + c];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```