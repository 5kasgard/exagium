```hypothesis
Family: label-cnn1d – a tiny 1D CNN (8 filters, kernel 3, ReLU, global average pooling, linear head).
Why: Anomalies are local temporal patterns (spike, step, frequency change) that a linear per-position model cannot capture; a small convolutional layer detects these motifs while staying extremely lightweight.
Failure signal: Dev accuracy does not exceed label-linear by ≥0.5% (≈10 correct items) or inference cost exceeds 2× label-linear.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score → Conv1d(1→8, kernel=3, pad=1) → ReLU → GlobalAvgPool → Linear(8→2).
Training: Adam, lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)), seed=1.
Export: magic=0x434E4E31, d, C, F, K; float32 mean[d], std[d], W_conv[F][K], b_conv[F], W_fc[C][F], b_fc[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
F, K = 8, 3          # filters, kernel size


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def conv1d_forward(x, W, b):          # x: (N, d), W: (F, K), b: (F,) -> (N, F, d)
    N, d = x.shape
    pad = K // 2
    xp = np.pad(x, ((0, 0), (pad, pad)), mode="constant")
    out = np.zeros((N, F, d), np.float32)
    for f in range(F):
        for k in range(K):
            out[:, f, :] += xp[:, k:k + d] * W[f, k]
        out[:, f, :] += b[f]
    return out


def conv1d_backward(go, x, W):        # go: (N, F, d), x: (N, d) -> dW(F,K), db(F), gx(N,d)
    N, d = x.shape
    pad = K // 2
    xp = np.pad(x, ((0, 0), (pad, pad)), mode="constant")
    dW = np.zeros_like(W)
    db = np.zeros(F, np.float32)
    gxp = np.zeros_like(xp)
    for f in range(F):
        db[f] = go[:, f, :].sum()
        for k in range(K):
            dW[f, k] = (go[:, f, :] * xp[:, k:k + d]).sum()
            gxp[:, k:k + d] += go[:, f, :] * W[f, k]
    gx = gxp[:, pad:pad + d]
    return dW, db, gx


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # per-position z-score
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = ((X - mu) / sd).astype(np.float32)          # (N, d)

    # init
    W_conv = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    W_fc = (rng.uniform(-1, 1, (C, F)) * math.sqrt(6.0 / F)).astype(np.float32)
    b_fc = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xn.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x, yy = Xn[idx], y[idx]
            # forward
            h = conv1d_forward(x, W_conv, b_conv)          # (B, F, d)
            h_relu = np.maximum(h, 0)
            pool = h_relu.mean(axis=2)                     # (B, F)
            logits = pool @ W_fc.T + b_fc                  # (B, C)
            # softmax + cross-entropy grad
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            probs /= len(yy)                               # (B, C)
            # backward
            g_pool = probs @ W_fc                          # (B, F)
            g_h_relu = g_pool[:, :, None] / d              # (B, F, d)  (avg pool grad)
            g_h = g_h_relu * (h > 0)
            dW_conv, db_conv, g_x = conv1d_backward(g_h, x, W_conv)
            dW_fc = probs.T @ pool + L2 * W_fc
            db_fc = probs.sum(axis=0)
            grads = [dW_conv, db_conv, dW_fc, db_fc]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # export
    magic, d_out, C_out, F_out, K_out = 0x434E4E31, d, C, F, K
    header = struct.pack("<5i", magic, d_out, C_out, F_out, K_out)
    body = (mu.tobytes() + sd.tobytes() +
            W_conv.astype("<f4").tobytes() + b_conv.astype("<f4").tobytes() +
            W_fc.astype("<f4").tobytes() + b_fc.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output record: 1 byte class (0/1). */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (C != 2 || K != 3 || d != 64 || F != 8) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 20
        + 4L * d * 2                     // mean, std
        + 4L * F * K                     // W_conv
        + 4L * F                         // b_conv
        + 4L * C * F                     // W_fc
        + 4L * C;                        // b_fc
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *mean = p; p += d;
    const float *std  = p; p += d;
    const float *W_conv = p; p += F * K;
    const float *b_conv = p; p += F;
    const float *W_fc   = p; p += C * F;
    const float *b_fc   = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *h    = malloc(F * d * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mean[j]) / std[j];
        // conv1d (pad=1, stride=1)
        for (int f = 0; f < F; f++) {
            float bias = b_conv[f];
            const float *wf = W_conv + f * K;
            for (int j = 0; j < d; j++) {
                float acc = bias;
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - 1;            // K=3, pad=1
                    float val = (idx >= 0 && idx < d) ? xn[idx] : 0.0f;
                    acc += val * wf[kk];
                }
                h[f * d + j] = acc > 0.0f ? acc : 0.0f;   // ReLU
            }
        }
        // global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int j = 0; j < d; j++) sum += h[f * d + j];
            pool[f] = sum / d;
        }
        // linear
        for (int c = 0; c < C; c++) {
            float acc = b_fc[c];
            for (int f = 0; f < F; f++) acc += pool[f] * W_fc[c * F + f];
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