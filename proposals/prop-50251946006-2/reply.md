```hypothesis
Family: label-cnn1d (tiny 1D CNN with weight sharing).
Why: The anomaly types (spike, level shift, frequency change) are local, shift-invariant patterns. A small convolutional layer can detect them with far fewer parameters than a per-position linear model, and global average pooling gives a fixed-size representation for the final linear classifier. This should match or beat label-linear accuracy while being much faster and smaller.
Failure sign: Dev accuracy ≤ label-linear (≈90%) or inference cost > 2× label-linear.
```
```python
"""label-cnn1d: tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: input (64,1) -> Conv1d(8 filters, kernel=5, padding=2) -> ReLU
-> GlobalAvgPool -> Linear(2) -> logits.  Weights exported as float32 little-endian.
Deterministic (seed 1), single-thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
CONV_OUT, KERNEL = 8, 5
PAD = KERNEL // 2
MAGIC = 0x434E4E31  # 'CNN1'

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

    # Normalize bytes to [-1, 1] globally
    Xf = (X.astype(np.float32) - 127.5) / 127.5  # (n, 64)
    Xf = Xf[:, None, :]  # (n, 1, 64)

    rng = np.random.default_rng(SEED)
    # Conv weights: (CONV_OUT, 1, KERNEL)
    Wc = (rng.uniform(-1, 1, (CONV_OUT, 1, KERNEL)) *
          math.sqrt(6.0 / KERNEL)).astype(np.float32)
    bc = np.zeros(CONV_OUT, np.float32)
    # FC weights: (C, CONV_OUT)
    Wf = (rng.uniform(-1, 1, (C, CONV_OUT)) *
          math.sqrt(6.0 / CONV_OUT)).astype(np.float32)
    bf = np.zeros(C, np.float32)

    params = [Wc, bc, Wf, bf]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    # Precompute sliding windows for all training data (n, 1, 64, KERNEL)
    Xpad = np.pad(Xf, ((0,0),(0,0),(PAD,PAD)), mode='constant')
    from numpy.lib.stride_tricks import sliding_window_view
    windows = sliding_window_view(Xpad, window_shape=KERNEL, axis=-1)  # (n,1,64,KERNEL)
    windows = windows[:, 0]  # (n, 64, KERNEL)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xw = windows[idx]          # (B, 64, KERNEL)
            yy = y[idx]                # (B,)
            B = len(yy)

            # Forward
            # Conv: (B, 64, KERNEL) @ (CONV_OUT, KERNEL)^T -> (B, 64, CONV_OUT) + bc
            conv = np.einsum('bik,ok->boi', xw, Wc[:,0]) + bc[:, None]  # (B, CONV_OUT, 64)
            relu = np.maximum(conv, 0)
            gap = relu.mean(axis=-1)     # (B, CONV_OUT)
            logits = gap @ Wf.T + bf     # (B, C)

            # Softmax cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            dlogits = probs / B  # (B, C)

            # Backward FC
            dWf = dlogits.T @ gap + L2 * Wf
            dbf = dlogits.sum(axis=0)
            dgap = dlogits @ Wf  # (B, CONV_OUT)

            # Backward GAP
            drelu = dgap[:, :, None] / 64.0  # (B, CONV_OUT, 64)

            # Backward ReLU
            drelu[conv <= 0] = 0

            # Backward Conv
            dWc = np.einsum('boi,bik->ok', drelu, xw) + L2 * Wc[:,0]
            dWc = dWc[:, None, :]  # (CONV_OUT, 1, KERNEL)
            dbc = drelu.sum(axis=(0, 2))

            grads = [dWc, dbc, dWf, dbf]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    out = struct.pack("<5i", MAGIC, d, C, CONV_OUT, KERNEL)
    out += Wc.astype("<f4").tobytes()
    out += bc.astype("<f4").tobytes()
    out += Wf.astype("<f4").tobytes()
    out += bf.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Each input record: 64 bytes. Output: one byte class index (0 or 1). */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], COUT = hd[3], K = hd[4];
    int PAD = K / 2;
    if (d != 64 || C != 2 || COUT != 8 || K != 5) { fprintf(stderr, "unexpected architecture\n"); return 3; }
    long expected = 20L + 4L * (COUT * K + COUT + C * COUT + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *Wc = (const float *)(hd + 5);
    const float *bc = Wc + COUT * K;
    const float *Wf = bc + COUT;
    const float *bf = Wf + C * COUT;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float in_f[64];
    float conv[8][64];
    float gap[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Normalize to [-1,1]
        for (int j = 0; j < d; j++) in_f[j] = (xi[j] - 127.5f) / 127.5f;

        // Conv1d: 8 filters, kernel 5, padding 2
        for (int oc = 0; oc < COUT; oc++) {
            const float *w = Wc + oc * K;
            for (int t = 0; t < d; t++) {
                float sum = bc[oc];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t - PAD + kk;
                    if (idx >= 0 && idx < d) sum += in_f[idx] * w[kk];
                }
                conv[oc][t] = sum > 0.0f ? sum : 0.0f; // ReLU
            }
        }

        // Global average pooling
        for (int oc = 0; oc < COUT; oc++) {
            float s = 0.0f;
            for (int t = 0; t < d; t++) s += conv[oc][t];
            gap[oc] = s / d;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = bf[c];
            for (int oc = 0; oc < COUT; oc++) sum += gap[oc] * Wf[c * COUT + oc];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```