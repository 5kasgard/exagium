```hypothesis
Family: label-conv1d — a tiny 1D CNN (kernel=3, 8 channels, global average pooling, linear head).
Why: The anomalies are temporal patterns (spikes, level shifts, frequency changes) in 64-sample windows.
     Weight-sharing convolutions capture local/invariant features better than per-position linear models,
     while staying extremely small (~178 params) and fast (~1.5k FLOPs/item).
Failure signal: Dev accuracy ≤ label-linear baseline, or instruction count > 2× label-linear without accuracy gain.
```

```python
"""label-conv1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score -> Conv1d(k=3, C_out=8, padding=1) -> ReLU -> GlobalAvgPool -> Linear(2).
Deterministic (seed 1), Adam lr=3e-3, L2=1e-4, batch=64, epochs=50.
Weights layout (little-endian):
  magic(0x434F4E56), d, k, C_out, C
  float32 mean[d], inv_std[d]
  float32 conv_w[C_out][k], conv_b[C_out]
  float32 fc_w[C_out][C], fc_b[C]"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, EPOCHS = 3e-3, 1e-4, 64, 50
KERNEL, C_OUT = 3, 8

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
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # tuning split: last 20% of train.in (file order)
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_va, y_va = X[split:], y[split:]

    # per-position normalization on training split
    mu = X_tr.mean(axis=0).astype(np.float32)
    sd = X_tr.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    inv_sd = 1.0 / sd

    def normalize(Xb):
        return (Xb.astype(np.float32) - mu) * inv_sd  # (n, d)

    Z_tr = normalize(X_tr)
    Z_va = normalize(X_va)

    rng = np.random.default_rng(SEED)
    # conv weights: [C_out, KERNEL]
    conv_w = (rng.uniform(-1, 1, (C_OUT, KERNEL)) * math.sqrt(6.0 / KERNEL)).astype(np.float32)
    conv_b = np.zeros(C_OUT, np.float32)
    # fc weights: [C_out, C]
    fc_w = (rng.uniform(-1, 1, (C_OUT, C)) * math.sqrt(6.0 / C_OUT)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(Zb):
        n_b = Zb.shape[0]
        # conv1d padding=1
        pad = np.pad(Zb, ((0,0), (1,1)), mode='constant')  # (n_b, d+2)
        # im2col: (n_b, d, KERNEL)
        col = np.lib.stride_tricks.sliding_window_view(pad, KERNEL, axis=1)
        # conv: (n_b, d, C_out)
        conv_out = np.einsum('bdk,ck->bdc', col, conv_w) + conv_b
        relu = np.maximum(conv_out, 0)
        pool = relu.mean(axis=1)  # (n_b, C_out)
        logits = pool @ fc_w + fc_b
        return logits, pool, relu, col

    def backward(grad_logits, pool, relu, col):
        # grad_logits: (n_b, C)
        grad_fc_w = pool.T @ grad_logits
        grad_fc_b = grad_logits.sum(axis=0)
        grad_pool = grad_logits @ fc_w.T  # (n_b, C_out)
        grad_relu = grad_pool[:, None, :]  # (n_b, 1, C_out)
        grad_relu = np.broadcast_to(grad_relu, relu.shape)  # (n_b, d, C_out)
        grad_relu[relu == 0] = 0
        # conv_w grad: (C_out, KERNEL)
        grad_conv_w = np.einsum('bdk,bdc->ck', col, grad_relu)
        grad_conv_b = grad_relu.sum(axis=(0,1))
        return grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b

    def softmax_grad(logits, yy):
        P = np.exp(logits - logits.max(axis=1, keepdims=True))
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(EPOCHS):
        order = rng.permutation(split)
        for s in range(0, split, BATCH):
            idx = order[s:s+BATCH]
            Zb, yy = Z_tr[idx], y_tr[idx]
            logits, pool, relu, col = forward(Zb)
            g = softmax_grad(logits, yy)
            grads = backward(g, pool, relu, col)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
                # L2
                if p is conv_w or p is fc_w:
                    p -= LR * L2 * p

    # final eval on validation (just for logging, not used)
    logits_va, _, _, _ = forward(Z_va)
    pred_va = logits_va.argmax(axis=1)
    acc = (pred_va == y_va).mean()
    print(f"val accuracy: {acc:.4f}", file=sys.stderr)

    # pack weights
    magic = 0x434F4E56  # 'CONV'
    hdr = struct.pack("<5i", magic, d, KERNEL, C_OUT, C)
    blob = hdr
    blob += mu.astype("<f4").tobytes()
    blob += inv_sd.astype("<f4").tobytes()
    blob += conv_w.astype("<f4").tobytes()
    blob += conv_b.astype("<f4").tobytes()
    blob += fc_w.astype("<f4").tobytes()
    blob += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(blob)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class (0/1). */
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
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C_out = hd[3], C = hd[4];
    if (d != 64 || K != 3 || C_out != 8 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20 + 4L * (2L * d + (long)C_out * K + C_out + (long)C_out * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *inv_sd = mean + d;
    const float *conv_w = inv_sd + d;
    const float *conv_b = conv_w + (long)C_out * K;
    const float *fc_w = conv_b + C_out;
    const float *fc_b = fc_w + (long)C_out * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float norm[64];
    float pool_sum[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            norm[j] = (xi[j] - mean[j]) * inv_sd[j];
        }

        // conv1d padding=1, ReLU, global avg pool
        for (int c = 0; c < C_out; c++) pool_sum[c] = 0.0f;

        for (int p = 0; p < d; p++) {
            for (int c = 0; c < C_out; c++) {
                float acc = conv_b[c];
                // kernel offsets -1, 0, 1
                for (int kk = 0; kk < 3; kk++) {
                    int idx = p + kk - 1;
                    float val = (idx >= 0 && idx < d) ? norm[idx] : 0.0f;
                    acc += val * conv_w[c * 3 + kk];
                }
                if (acc < 0) acc = 0.0f; // ReLU
                pool_sum[c] += acc;
            }
        }

        for (int c = 0; c < C_out; c++) pool_sum[c] /= d;

        // linear
        for (int cl = 0; cl < C; cl++) {
            float acc = fc_b[cl];
            for (int c = 0; c < C_out; c++) acc += pool_sum[c] * fc_w[c * C + cl];
            logits[cl] = acc;
        }

        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```