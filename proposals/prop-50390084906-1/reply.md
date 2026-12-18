```hypothesis
Family: label-conv1d (1D convolution + global max pooling + linear). Anomalies are local (spike, level shift) or spectral (frequency change) patterns in a 1D time series. A small 1D CNN with a few filters learns translation-invariant detectors for these motifs; global max pooling summarizes presence anywhere in the 64-sample window. Expected to beat label-linear because linear per-position features cannot capture frequency shifts or local shape. Failure mode: if 8 filters of size 5 are insufficient, dev accuracy will not exceed label-linear.
```
```python
"""label-conv1d: 1D CNN for fixed-length byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: input (64,) -> per-position z-score -> Conv1d(1->8, k=5, pad=2) -> ReLU -> GlobalMaxPool -> Linear(8->2).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(30, ceil(600000/n)). Deterministic seed=1."""
import json, math, struct, sys

import numpy as np

C_OUT, K, SEED = 8, 5, 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 30

MAGIC = 0x434F4E56  # "CONV"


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
    n = X.shape[0]

    # per-position z-score on training set
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = ((X - mu) / sd).astype(np.float32)  # (n, d)

    # add channel dimension: (n, 1, d)
    Xn = Xn[:, None, :]

    rng = np.random.default_rng(SEED)
    # Conv weights: (C_out, 1, K)
    Wc = (rng.uniform(-1, 1, (C_OUT, 1, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    bc = np.zeros(C_OUT, np.float32)
    # Linear: (C_out, 2)
    Wl = (rng.uniform(-1, 1, (C_OUT, 2)) * math.sqrt(6.0 / C_OUT)).astype(np.float32)
    bl = np.zeros(2, np.float32)

    params = [Wc, bc, Wl, bl]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def conv1d(x, W, b):  # x: (B,1,d), W: (C,1,K), b: (C,) -> (B,C,d)
        B, _, d = x.shape
        C, _, K = W.shape
        pad = K // 2
        xp = np.pad(x, ((0,0),(0,0),(pad,pad)), mode='constant')
        out = np.zeros((B, C, d), np.float32)
        for i in range(d):
            window = xp[:, :, i:i+K]  # (B,1,K)
            out[:, :, i] = (window * W).sum(axis=(1,2)) + b
        return out

    def forward(x):
        h = conv1d(x, Wc, bc)
        h = np.maximum(h, 0)
        h = h.max(axis=2)  # global max pool -> (B, C)
        logits = h @ Wl + bl  # (B, 2)
        return logits, h

    def loss_grad(logits, y):
        # softmax cross-entropy gradient
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), y] -= 1.0
        return probs / B  # (B, 2)

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = Xn[idx], y[idx]
            logits, h = forward(xb)
            g = loss_grad(logits, yb)  # (B,2)

            # gradients
            # linear
            gWl = h.T @ g + L2 * Wl
            gbl = g.sum(axis=0)
            # conv
            gh = g @ Wl.T  # (B, C)
            # ReLU mask
            gh = gh * (h > 0)  # but h is after max pool! Need to route gradient to max positions.
            # We must recompute conv and max pool with indices to backprop correctly.
            # For simplicity and speed, we redo forward with tracking.
            # Given small size, we can do a manual backward for the max pool.

            # Recompute conv and max pool with indices
            B = xb.shape[0]
            h_conv = conv1d(xb, Wc, bc)  # (B, C, d)
            h_relu = np.maximum(h_conv, 0)
            max_idx = h_relu.argmax(axis=2)  # (B, C)
            # gradient wrt h_relu
            gh_relu = np.zeros_like(h_relu)
            for b in range(B):
                for c in range(C_OUT):
                    gh_relu[b, c, max_idx[b, c]] = gh[b, c]
            # gradient wrt h_conv (ReLU)
            gh_conv = gh_relu * (h_conv > 0)
            # gradient wrt Wc, bc
            gWc = np.zeros_like(Wc)
            gbc = np.zeros_like(bc)
            for b in range(B):
                for c in range(C_OUT):
                    for i in range(d):
                        window = xb[b, 0, i:i+K] if i+K <= d else np.pad(xb[b, 0, i:], (0, i+K-d), 'constant')
                        gWc[c, 0] += gh_conv[b, c, i] * window
                    gbc[c] += gh_conv[b, c].sum()
            gWc += L2 * Wc

            grads = [gWc, gbc, gWl, gbl]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # export
    out = struct.pack("<4I", MAGIC, d, C_OUT, K)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += Wc.astype("<f4").tobytes()
    out += bc.astype("<f4").tobytes()
    out += Wl.astype("<f4").tobytes()
    out += bl.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: 1 byte class (0/1). */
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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x434F4E56) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], C = hd[2], K = hd[3];
    if (d != 64 || C != 8 || K != 5) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 16
        + (size_t)d * 4 * 2          // mu, sd
        + (size_t)C * 1 * K * 4      // Wc
        + (size_t)C * 4              // bc
        + (size_t)C * 2 * 4          // Wl
        + 2 * 4;                     // bl
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mu = (const float *)(wb + 16);
    const float *sd = mu + d;
    const float *Wc = sd + d;
    const float *bc = Wc + C * K;
    const float *Wl = bc + C;
    const float *bl = Wl + C * 2;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float xn[64];
    float conv_out[8][64];
    float pool_out[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            xn[j] = (xi[j] - mu[j]) / sd[j];
        }

        // conv1d with padding=2 (K=5)
        for (int c = 0; c < C; c++) {
            for (int j = 0; j < d; j++) {
                float sum = bc[c];
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - 2;
                    float val = (idx >= 0 && idx < d) ? xn[idx] : 0.0f;
                    sum += val * Wc[c * K + kk];
                }
                conv_out[c][j] = sum > 0.0f ? sum : 0.0f; // ReLU
            }
            // global max pool
            float mx = conv_out[c][0];
            for (int j = 1; j < d; j++) if (conv_out[c][j] > mx) mx = conv_out[c][j];
            pool_out[c] = mx;
        }

        // linear
        logits[0] = bl[0];
        logits[1] = bl[1];
        for (int c = 0; c < C; c++) {
            logits[0] += pool_out[c] * Wl[c * 2 + 0];
            logits[1] += pool_out[c] * Wl[c * 2 + 1];
        }

        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```