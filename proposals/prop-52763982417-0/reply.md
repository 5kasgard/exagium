```hypothesis
Family: label-conv1d (1D CNN with global pooling). The 64-sample windows have strong temporal structure; anomalies are local (spikes, level-shift edges, frequency changes). A tiny 1D convolution (8 filters, kernel 5) + ReLU + global average pooling + linear head captures these patterns with ~3K MACs/item, far cheaper than an MLP and more expressive than linear on raw bytes. If dev accuracy does not exceed label-linear by ≥2 pp, the inductive bias is wrong for this task.
```
```python
"""label-conv1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score → Conv1d(1→F, K, padding=K//2) → ReLU → GlobalAvgPool → Linear(F→C).
Exported weights: magic 0x434F4E31, d, F, K, C; float32 mean[d], std[d], W_conv[F][K], b_conv[F], W_lin[F][C], b_lin[C]."""
import json, math, struct, sys

import numpy as np

F = 8          # number of filters
K = 5          # kernel size (odd)
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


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
    assert d == 64 and C == 2 and K % 2 == 1

    rng = np.random.default_rng(SEED)

    # per-position normalization
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = ((X.astype(np.float32) - mu) / sd)[:, :, None]   # (n, d, 1)

    # init conv weights
    W_conv = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    # init linear weights
    W_lin = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(x):
        # x: (n, d, 1)
        n = x.shape[0]
        # conv with padding
        pad = K // 2
        xp = np.pad(x, ((0,0), (pad,pad), (0,0)), mode='constant')
        # im2col
        col = np.lib.stride_tricks.sliding_window_view(xp.squeeze(-1), K, axis=1)  # (n, d, K)
        h = col @ W_conv.T + b_conv      # (n, d, F)
        h = np.maximum(h, 0)             # ReLU
        h = h.mean(axis=1)               # global avg pool → (n, F)
        logits = h @ W_lin + b_lin       # (n, C)
        return logits, h

    def softmax_grad(logits, yy):
        P = np.exp(logits - logits.max(axis=1, keepdims=True))
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / X.shape[0]))):
        order = rng.permutation(X.shape[0])
        for s in range(0, X.shape[0], BATCH):
            idx = order[s:s + BATCH]
            xb, yb = Xn[idx], y[idx]
            logits, h = forward(xb)
            g = softmax_grad(logits, yb)                 # (B, C)
            # linear grads
            gW_lin = h.T @ g + L2 * W_lin
            gb_lin = g.sum(axis=0)
            # backprop to h
            gh = g @ W_lin.T                             # (B, F)
            gh *= (h > 0)                                # ReLU mask
            # conv grads via im2col
            pad = K // 2
            xbp = np.pad(xb, ((0,0), (pad,pad), (0,0)), mode='constant')
            col = np.lib.stride_tricks.sliding_window_view(xbp.squeeze(-1), K, axis=1)  # (B, d, K)
            gW_conv = gh.transpose(0,2,1) @ col + L2 * W_conv  # (F, K)  -- wait, shape mismatch
            # gh: (B, F), col: (B, d, K) → need (F, K)
            # For each filter f: sum_b sum_t gh[b,f] * col[b,t,:]
            gW_conv = np.einsum('bf,btk->fk', gh, col) + L2 * W_conv
            gb_conv = gh.sum(axis=0)

            grads = [gW_conv, gb_conv, gW_lin, gb_lin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # pack weights
    out = struct.pack("<5i", 0x434F4E31, d, F, K, C)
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
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes. Output: 1 byte class (argmax). */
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x434F4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    int pad = K / 2;
    long expected = 20L + 4L * (2L*d + (long)F*K + F + (long)F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *W_conv = sd + d;
    const float *b_conv = W_conv + (long)F * K;
    const float *W_lin = b_conv + F;
    const float *b_lin = W_lin + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *h = malloc(d * F * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mu[j]) / sd[j];

        // conv1d with padding, ReLU
        for (int f = 0; f < F; f++) {
            const float *wf = W_conv + (long)f * K;
            float bf = b_conv[f];
            for (int j = 0; j < d; j++) {
                float acc = bf;
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - pad;
                    float v = (idx >= 0 && idx < d) ? xn[idx] : 0.0f;
                    acc += v * wf[kk];
                }
                h[(long)j * F + f] = acc > 0.0f ? acc : 0.0f;
            }
        }

        // global average pool
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int j = 0; j < d; j++) sum += h[(long)j * F + f];
            pool[f] = sum / d;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float acc = b_lin[c];
            for (int f = 0; f < F; f++) acc += pool[f] * W_lin[(long)f * C + c];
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