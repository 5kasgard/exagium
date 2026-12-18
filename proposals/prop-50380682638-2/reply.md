```hypothesis
Family: label-conv1d — a tiny 1D CNN (8 filters, kernel 5, global average pooling, linear head) with per-position input normalization. The anomalies (spikes, level shifts, frequency changes) are local temporal patterns that convolutions capture naturally, while label-linear treats each time step independently. If dev accuracy does not exceed label-linear by ≥1 pp, or if inference cost exceeds ~2× label-linear, the hypothesis fails.
```
```python
"""label-conv1d: tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: per-position z-score -> Conv1d(1->8, k=5, pad=2) -> ReLU -> GlobalAvgPool -> Linear(8->C).
Exports: magic(0x434F4E56), d, F, K, C; mean[d], std[d]; W_conv[F,K], b_conv[F]; W_fc[F,C], b_fc[C] (all float32 LE)."""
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


def conv1d_forward(x, W, b):  # x: (N, d), W: (F, K), b: (F,) -> (N, d, F)
    N, d = x.shape
    pad = K // 2
    xp = np.pad(x, ((0, 0), (pad, pad)), mode="constant")
    out = np.zeros((N, d, F), np.float32)
    for f in range(F):
        for k in range(K):
            out[:, :, f] += xp[:, k:k + d] * W[f, k]
    out += b
    return out


def conv1d_backward(x, grad_out, W):  # grad_out: (N, d, F) -> grad_W (F,K), grad_b (F,), grad_x (N,d)
    N, d = x.shape
    pad = K // 2
    xp = np.pad(x, ((0, 0), (pad, pad)), mode="constant")
    grad_W = np.zeros((F, K), np.float32)
    grad_b = grad_out.sum(axis=(0, 1))
    grad_xp = np.zeros_like(xp)
    for f in range(F):
        for k in range(K):
            grad_W[f, k] = (grad_out[:, :, f] * xp[:, k:k + d]).sum()
            grad_xp[:, k:k + d] += grad_out[:, :, f, None] * W[f, k]
    grad_x = grad_xp[:, pad:pad + d]
    return grad_W, grad_b, grad_x


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_bytes.shape[1]
    rng = np.random.default_rng(SEED)

    # per-position normalization stats
    Xf = X_bytes.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std  # (N, d)

    # init weights
    W_conv = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / (K))).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    W_fc = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b_fc = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    n = Xn.shape[0]
    steps = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]          # (B, d)
            yy = y[idx]          # (B,)

            # forward
            h = conv1d_forward(x, W_conv, b_conv)      # (B, d, F)
            h_relu = np.maximum(h, 0)
            pool = h_relu.mean(axis=1)                 # (B, F)
            logits = pool @ W_fc + b_fc                # (B, C)

            # softmax + cross-entropy grad
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = (probs / len(yy)).astype(np.float32)  # (B, C)

            # backward
            grad_pool = grad_logits @ W_fc.T                    # (B, F)
            grad_W_fc = pool.T @ grad_logits + L2 * W_fc
            grad_b_fc = grad_logits.sum(axis=0)

            grad_h_relu = grad_pool[:, None, :] / d             # (B, 1, F) -> broadcast to (B, d, F)
            grad_h = grad_h_relu * (h > 0)
            grad_W_conv, grad_b_conv, grad_x = conv1d_backward(x, grad_h, W_conv)
            grad_W_conv += L2 * W_conv

            grads = [grad_W_conv, grad_b_conv, grad_W_fc, grad_b_fc]
            steps += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** steps)
                v_hat = v / (1 - 0.999 ** steps)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    magic = 0x434F4E56  # 'CONV'
    out = struct.pack("<5i", magic, d, F, K, C)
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
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d from weights). Output record: 1 byte class (argmax). */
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
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d <= 0 || F <= 0 || K <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20 + 4L * (2L * d + (long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(wbuf + 20);
    const float *std  = mean + d;
    const float *Wc   = std + d;
    const float *bc   = Wc + (long)F * K;
    const float *Wf   = bc + F;
    const float *bf   = Wf + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(sizeof(float) * d);
    float *h  = malloc(sizeof(float) * d * F);
    float *pool = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);
    int pad = K / 2;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++)
            xn[j] = (xi[j] - mean[j]) / std[j];

        // conv1d + ReLU
        for (int f = 0; f < F; f++) {
            for (int j = 0; j < d; j++) {
                float acc = bc[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - pad;
                    float val = (idx >= 0 && idx < d) ? xn[idx] : 0.0f;
                    acc += val * Wc[(long)f * K + kk];
                }
                h[(long)j * F + f] = acc > 0.0f ? acc : 0.0f;
            }
        }

        // global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int j = 0; j < d; j++) sum += h[(long)j * F + f];
            pool[f] = sum / d;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float acc = bf[c];
            for (int f = 0; f < F; f++) acc += pool[f] * Wf[(long)f * C + c];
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