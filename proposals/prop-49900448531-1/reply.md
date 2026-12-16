```hypothesis
Family: label-cnn1d (1D convolution + global max pooling + linear). Anomalies in sinusoids (spikes, level shifts, frequency changes) manifest as local temporal patterns that a small 1D CNN can detect better than per-position linear models. The model uses 8 filters of kernel size 5 with ReLU, global max pooling over 64 positions, and a 2-class linear head. Per-position z-score normalization preserves the label-linear preprocessing. If dev accuracy does not exceed label-linear by >0.5%, the local-pattern hypothesis fails.
```
```python
"""label-cnn1d: 1D CNN (8 filters, kernel 5, ReLU) + global max pool + linear for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Exports: magic(0x434E4E31), d=64, K=8, ksize=5, C=2; float32 mean[64], std[64]; Wf[8,5], dense_W[8,2], dense_b[2]."""
import json, math, struct, sys

import numpy as np

K, KSIZE, SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 8, 5, 1, 3e-3, 1e-4, 64, 600000, 100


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
    C = card["classes"]
    n, d = X.shape
    assert d == 64 and C == 2 and KSIZE == 5

    rng = np.random.default_rng(SEED)

    # Per-position z-score
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = ((X - mu) / sd).astype(np.float32)  # (n, 64)

    # Initialize weights
    # Filters: (K, KSIZE)
    Wf = (rng.uniform(-1, 1, (K, KSIZE)) * math.sqrt(6.0 / KSIZE)).astype(np.float32)
    # Dense: (K, C)
    Wd = (rng.uniform(-1, 1, (K, C)) * math.sqrt(6.0 / K)).astype(np.float32)
    bd = np.zeros(C, np.float32)

    params = [Wf, Wd, bd]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward_batch(xb):  # xb: (b, 64)
        b = xb.shape[0]
        # Conv1D with padding=2 (same)
        # xb_padded: (b, 64+4)
        xb_pad = np.pad(xb, ((0, 0), (2, 2)), mode='constant')
        # conv: for each filter, slide over 64 positions
        conv_out = np.zeros((b, 64, K), np.float32)
        for k in range(K):
            w = Wf[k]  # (5,)
            for pos in range(64):
                conv_out[:, pos, k] = np.dot(xb_pad[:, pos:pos+KSIZE], w)
        # ReLU
        relu_out = np.maximum(conv_out, 0)
        # Global max pool over time -> (b, K)
        pooled = relu_out.max(axis=1)
        # Dense
        logits = pooled @ Wd + bd  # (b, C)
        return logits, pooled, relu_out, conv_out

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = Xn[idx], y[idx]
            logits, pooled, relu_out, conv_out = forward_batch(xb)
            g = softmax_grad(logits, yb)  # (b, C)

            # Gradients
            # Dense
            grad_Wd = pooled.T @ g + L2 * Wd
            grad_bd = g.sum(axis=0)

            # Backprop through max pool: only max positions get gradient
            # relu_out: (b, 64, K), pooled: (b, K)
            # For each batch and filter, find argmax over 64 positions
            grad_pooled = g @ Wd.T  # (b, K)
            grad_relu = np.zeros_like(relu_out)
            for bi in range(len(yb)):
                for k in range(K):
                    pos = np.argmax(relu_out[bi, :, k])
                    grad_relu[bi, pos, k] = grad_pooled[bi, k]

            # Backprop through ReLU
            grad_conv = grad_relu * (conv_out > 0)

            # Backprop through conv: grad_Wf[k, :] = sum_{b,pos} grad_conv[b,pos,k] * xb_pad[b, pos:pos+5]
            grad_Wf = np.zeros_like(Wf)
            xb_pad = np.pad(xb, ((0, 0), (2, 2)), mode='constant')
            for k in range(K):
                for pos in range(64):
                    gcp = grad_conv[:, pos, k]  # (b,)
                    if np.any(gcp):
                        grad_Wf[k] += xb_pad[:, pos:pos+KSIZE].T @ gcp
            grad_Wf += L2 * Wf

            grads = [grad_Wf, grad_Wd, grad_bd]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Export
    # magic, d, K, KSIZE, C
    header = struct.pack("<5i", 0x434E4E31, d, K, KSIZE, C)
    out = header
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += Wf.astype("<f4").tobytes()
    out += Wd.astype("<f4").tobytes()
    out += bd.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * 1D CNN: 8 filters, kernel 5, ReLU, global max pool, linear 8->2.
 * Weights: magic, d=64, K=8, ksize=5, C=2; float32 mean[64], std[64], Wf[8*5], Wd[8*2], bd[2]. */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], KSIZE = hd[3], C = hd[4];
    if (d != 64 || K != 8 || KSIZE != 5 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20L + (long)d * 4 * 2 + (long)K * KSIZE * 4 + (long)K * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *Wf   = std + d;           // [K][KSIZE]
    const float *Wd   = Wf + (long)K * KSIZE; // [K][C]
    const float *bd   = Wd + (long)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float xn[64];
    float conv[64][8];
    float pooled[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            xn[j] = (xi[j] - mean[j]) / std[j];
        }

        // Conv1D with padding=2 (same)
        // For each filter
        for (int f = 0; f < K; f++) {
            const float *wf = Wf + f * KSIZE;
            for (int p = 0; p < d; p++) {
                float sum = 0.0f;
                for (int kk = 0; kk < KSIZE; kk++) {
                    int idx = p + kk - 2; // padding 2
                    float val = (idx >= 0 && idx < d) ? xn[idx] : 0.0f;
                    sum += val * wf[kk];
                }
                conv[p][f] = sum > 0.0f ? sum : 0.0f; // ReLU
            }
        }

        // Global max pool
        for (int f = 0; f < K; f++) {
            float mx = conv[0][f];
            for (int p = 1; p < d; p++) if (conv[p][f] > mx) mx = conv[p][f];
            pooled[f] = mx;
        }

        // Dense
        for (int c = 0; c < C; c++) {
            float sum = bd[c];
            for (int f = 0; f < K; f++) sum += pooled[f] * Wd[f * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```