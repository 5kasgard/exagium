```hypothesis
Family: label-conv1d – a tiny 1D convolution (kernel 3, 16 channels) with global max-pooling on top of per-position z-scored inputs.
Why: The anomalies (spike, level shift, frequency change) are local temporal patterns; a width-3 convolution can detect them better than a position-wise linear layer. The model adds only ~200 parameters, so inference stays fast (a few hundred FLOPs/item).
Failure signal: If dev accuracy does not beat label-linear by >1 % the convolution adds no value for this task.
```

```python
"""label-conv1d: 1D conv (kernel 3, H channels) + global max-pool + linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Hyper-parameters (chosen on the last 20% of train.in)
H = 16          # conv output channels
K = 3           # kernel size
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 64
    C = card["classes"]                 # 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Split: last 20% for validation (tuning split), first 80% for training
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_va, y_va = X[split:], y[split:]

    # Per-position mean/std on training split
    mu = X_tr.mean(axis=0).astype(np.float32)
    sd = X_tr.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0

    def normalize(Xb):
        return (Xb.astype(np.float32) - mu) / sd   # (B, d)

    # Model parameters
    rng = np.random.default_rng(SEED)
    # conv: (H, K)
    conv_w = (rng.normal(0, math.sqrt(2.0 / K), (H, K)).astype(np.float32))
    conv_b = np.zeros(H, np.float32)
    # fc: (H, C)
    fc_w = (rng.normal(0, math.sqrt(2.0 / H), (H, C)).astype(np.float32))
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward(Z):  # Z: (B, d)
        B = Z.shape[0]
        # conv
        P = d - K + 1
        conv_out = np.zeros((B, H, P), np.float32)
        for h in range(H):
            for k in range(K):
                conv_out[:, h, :] += Z[:, k:k+P] * conv_w[h, k]
        conv_out += conv_b.reshape(1, H, 1)
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # global max pool
        pooled = conv_out.max(axis=2)          # (B, H)
        # fc
        logits = pooled @ fc_w + fc_b          # (B, C)
        return logits, conv_out, pooled

    def loss_grad(logits, yb):
        # softmax cross-entropy gradient
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), yb] -= 1.0
        return probs / B   # (B, C)

    n_tr = X_tr.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_tr))
    for ep in range(epochs):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s+BATCH]
            Zb = normalize(X_tr[idx])
            yb = y_tr[idx]
            logits, conv_out, pooled = forward(Zb)
            g = loss_grad(logits, yb)          # (B, C)

            # fc gradients
            grad_fc_w = pooled.T @ g + L2 * fc_w   # (H, C)
            grad_fc_b = g.sum(axis=0)              # (C,)

            # backprop through max-pool: need gradient wrt conv_out
            # gradient from fc to pooled
            g_pooled = g @ fc_w.T                  # (B, H)
            # max-pool: gradient goes to the max positions
            g_conv_out = np.zeros_like(conv_out)
            for b in range(B):
                for h in range(H):
                    p_max = np.argmax(conv_out[b, h])
                    g_conv_out[b, h, p_max] = g_pooled[b, h]

            # ReLU backprop
            g_conv_out[conv_out <= 0] = 0

            # conv gradients
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = g_conv_out.sum(axis=(0, 2))   # (H,)
            for h in range(H):
                for k in range(K):
                    grad_conv_w[h, k] = (Zb[:, k:k+P] * g_conv_out[:, h, :]).sum()
            grad_conv_w += L2 * conv_w

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # After training, write weights.bin
    # Layout: magic, d, H, K, C, mu[d], sd[d], conv_w[H*K], conv_b[H], fc_w[H*C], fc_b[C]
    magic = 0x434F4E56  # 'CONV'
    out = struct.pack("<5i", magic, d, H, K, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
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
    if (nw < 20) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hdr = (int32_t *)wb;
    if (hdr[0] != 0x434F4E56) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hdr[1], H = hdr[2], K = hdr[3], C = hdr[4];
    if (d != 64 || C != 2 || H <= 0 || K != 3) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20 + 4L*(d + d + H*K + H + H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(hdr + 5);
    const float *sd = mu + d;
    const float *conv_w = sd + d;
    const float *conv_b = conv_w + H*K;
    const float *fc_w = conv_b + H;
    const float *fc_b = fc_w + H*C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *znorm = malloc(d * sizeof(float));
    float *conv_out = malloc(H * (d - K + 1) * sizeof(float));
    float *pooled = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) znorm[j] = (xi[j] - mu[j]) / sd[j];

        // conv + ReLU
        int P = d - K + 1;
        for (int h = 0; h < H; h++) {
            float bias = conv_b[h];
            for (int p = 0; p < P; p++) {
                float acc = bias;
                for (int kk = 0; kk < K; kk++) acc += znorm[p+kk] * conv_w[h*K + kk];
                conv_out[h*P + p] = acc > 0 ? acc : 0;
            }
        }

        // global max pool
        for (int h = 0; h < H; h++) {
            float mx = conv_out[h*P];
            for (int p = 1; p < P; p++) if (conv_out[h*P + p] > mx) mx = conv_out[h*P + p];
            pooled[h] = mx;
        }

        // fc
        for (int c = 0; c < C; c++) {
            float acc = fc_b[c];
            for (int h = 0; h < H; h++) acc += pooled[h] * fc_w[h*C + c];
            logits[c] = acc;
        }

        // argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```