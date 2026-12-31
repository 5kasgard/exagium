```hypothesis
Family: label-cnn1d — a tiny 1D CNN (8 filters, kernel=3, ReLU, global max-pool, linear head) on per-position z-scored bytes.
Why: anomalies are local temporal patterns (spike, level shift, frequency change) that a linear per-position model cannot jointly capture; a width-3 convolution with max-pooling detects them translation-invariantly with minimal compute.
Failure signal: if dev accuracy does not exceed label-linear by ≥0.5 % the CNN's inductive bias adds no value here.
```
```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences (deterministic, numpy only).
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score → Conv1d(1→8, kernel=3, padding=1) → ReLU → GlobalMaxPool → Linear(8→2).
Exported binary: magic 0x434E4E31, d, H, C, k; float32 mean[d], std[d], conv_w[H][k], conv_b[H], fc_w[C][H], fc_b[C]."""
import json, math, struct, sys

import numpy as np

H = 8
K = 3
SEED = 1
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
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_bytes.shape[1]
    assert d == 64 and C == 2 and H > 0 and K == 3

    rng = np.random.default_rng(SEED)

    # per-position z-score
    mu = X_bytes.mean(axis=0).astype(np.float32)
    sd = X_bytes.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    X = ((X_bytes.astype(np.float32) - mu) / sd)  # (N, d)

    # parameters
    conv_w = (rng.uniform(-1, 1, (H, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    conv_b = np.zeros(H, np.float32)
    fc_w = (rng.uniform(-1, 1, (C, H)) * math.sqrt(6.0 / H)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)
    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(x):
        # x: (B, d)
        B = x.shape[0]
        # conv: pad=1, stride=1 → (B, H, d)
        x_pad = np.pad(x, ((0, 0), (1, 1)), mode='constant')  # (B, d+2)
        conv_out = np.zeros((B, H, d), np.float32)
        for h in range(H):
            for k in range(K):
                conv_out[:, h, :] += x_pad[:, k:k+d] * conv_w[h, k]
        conv_out += conv_b.reshape(1, H, 1)
        h = np.maximum(conv_out, 0)  # ReLU
        # global max pool over time
        pooled = h.max(axis=2)  # (B, H)
        logits = pooled @ fc_w.T + fc_b  # (B, C)
        return logits, h, pooled

    def backward(x, y, logits, h, pooled):
        B = x.shape[0]
        # softmax + cross-entropy gradient
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(B), y] -= 1.0
        probs /= B  # (B, C)

        # fc gradients
        grad_fc_w = probs.T @ pooled + L2 * fc_w
        grad_fc_b = probs.sum(axis=0)

        # pool gradient: max-pool routes gradient to max positions
        grad_pool = probs @ fc_w  # (B, H)
        grad_h = np.zeros_like(h)
        for b in range(B):
            for hh in range(H):
                max_pos = np.argmax(h[b, hh])
                grad_h[b, hh, max_pos] = grad_pool[b, hh]

        # ReLU gradient
        grad_conv = grad_h * (h > 0)

        # conv gradients
        x_pad = np.pad(x, ((0, 0), (1, 1)), mode='constant')
        grad_conv_w = np.zeros_like(conv_w)
        grad_conv_b = grad_conv.sum(axis=(0, 2))
        for hh in range(H):
            for k in range(K):
                grad_conv_w[hh, k] = (grad_conv[:, hh, :] * x_pad[:, k:k+d]).sum() + L2 * conv_w[hh, k]

        return [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

    t = 0
    n = X.shape[0]
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            logits, h, pooled = forward(xb)
            grads = backward(xb, yb, logits, h, pooled)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # pack weights
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<5I", magic, d, H, C, K)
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
    unsigned char *wb = slurp(argv[1], &nw);
    uint32_t *hd = (uint32_t *)wb;
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], K = hd[4];
    if (d != 64 || C != 2 || H != 8 || K != 3) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20 + 4L * (2L * d + H * K + H + C * H + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *conv_w = sd + d;
    const float *conv_b = conv_w + H * K;
    const float *fc_w = conv_b + H;
    const float *fc_b = fc_w + C * H;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float x_norm[64];
    float conv_out[8][64];
    float pooled[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* normalize */
        for (int j = 0; j < d; j++) {
            float v = (float)xi[j];
            x_norm[j] = (v - mu[j]) / sd[j];
        }

        /* conv1d: 8 filters, kernel=3, padding=1 */
        for (int h = 0; h < H; h++) {
            const float *w = conv_w + h * K;
            float b = conv_b[h];
            for (int j = 0; j < d; j++) {
                float acc = b;
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - 1;
                    float xv = (idx >= 0 && idx < d) ? x_norm[idx] : 0.0f;
                    acc += xv * w[kk];
                }
                conv_out[h][j] = acc > 0.0f ? acc : 0.0f; /* ReLU */
            }
        }

        /* global max pool */
        for (int h = 0; h < H; h++) {
            float m = conv_out[h][0];
            for (int j = 1; j < d; j++) if (conv_out[h][j] > m) m = conv_out[h][j];
            pooled[h] = m;
        }

        /* linear head */
        for (int c = 0; c < C; c++) {
            float acc = fc_b[c];
            for (int h = 0; h < H; h++) acc += pooled[h] * fc_w[c * H + h];
            logits[c] = acc;
        }

        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```