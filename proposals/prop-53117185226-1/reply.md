```hypothesis
Family: label-cnn1d (tiny 1D CNN with global pooling). Sinusoidal anomalies (spikes, level shifts, frequency changes) have distinct local and global temporal signatures that per-byte linear models miss. Two conv layers (8 filters, kernel 5) + global average pooling + 2-class linear head (~400 params) should beat label-linear on dev accuracy while keeping inference under ~10k FLOPs/item. Failure: dev accuracy ≤ label-linear or inference >2× label-linear cycles.
```
```python
"""label-cnn1d: Tiny 1D CNN for fixed-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: Input(64) -> Conv1(8@5,pad=2) -> ReLU -> Conv2(8@5,pad=2) -> ReLU -> GAP -> Dense(2).
Exported as int32 magic 0x434E4E31, d=64, C=2, F=8, K=5; float32 W1[F][K], b1[F], W2[F][F][K], b2[F], W3[F][C], b3[C].
Deterministic (seed 1), Adam lr=1e-3, L2=1e-4, batch=64, epochs=min(200, ceil(800000/n))."""
import json, math, struct, sys

import numpy as np

F, K = 8, 5
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 800000, 200


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def im2col(x, kernel, pad):
    """x: (n, d) -> (n, d, kernel) with zero padding"""
    n, d = x.shape
    xp = np.pad(x, ((0, 0), (pad, pad)), mode='constant')
    cols = np.lib.stride_tricks.sliding_window_view(xp, kernel, axis=1)
    return cols  # (n, d, kernel)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    assert d == 64 and C == 2 and K == 5 and F == 8

    rng = np.random.default_rng(SEED)

    # Normalize input to [-1, 1] roughly: bytes are (x+4)/8*255 -> x in [-4,4] approx
    Xf = (X.astype(np.float32) - 127.5) / 127.5  # [-1, 1]

    # He init for ReLU
    W1 = (rng.normal(0, math.sqrt(2.0 / K), (F, K)).astype(np.float32))
    b1 = np.zeros(F, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / (F * K)), (F, F, K)).astype(np.float32))
    b2 = np.zeros(F, np.float32)
    W3 = (rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32))
    b3 = np.zeros(C, np.float32)

    params = [W1, b1, W2, b2, W3, b3]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xf.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    pad = K // 2

    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xf[idx]           # (b, d)
            yy = y[idx]           # (b,)
            b = x.shape[0]

            # Forward
            # Conv1: (b, d, K) @ (F, K)^T -> (b, d, F)
            x_col = im2col(x, K, pad)           # (b, d, K)
            z1 = np.einsum('bdk,fk->bdf', x_col, W1) + b1  # (b, d, F)
            a1 = np.maximum(z1, 0)

            # Conv2: (b, d, K) @ (F, F, K) -> (b, d, F)
            a1_col = im2col(a1, K, pad)         # (b, d, F, K) -> need reshape
            # a1_col is (b, d, K) per filter? No, sliding_window_view on (b,d,F) gives (b,d,F,K)
            # Actually need to do per filter group. Let's reshape.
            a1_col = np.lib.stride_tricks.sliding_window_view(
                np.pad(a1, ((0,0),(pad,pad),(0,0)), mode='constant'), K, axis=1)  # (b, d, F, K)
            # z2[b,d,f2] = sum_{f1,k} a1_col[b,d,f1,k] * W2[f2,f1,k] + b2[f2]
            z2 = np.einsum('bdfk,f2fk->bdf2', a1_col, W2) + b2  # (b, d, F)
            a2 = np.maximum(z2, 0)

            # Global average pool over d
            gap = a2.mean(axis=1)               # (b, F)

            # Dense
            logits = gap @ W3 + b3              # (b, C)

            # Softmax + cross-entropy grad
            logits = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            grad_logits = probs / b             # (b, C)

            # Backprop
            # grad_W3 = gap.T @ grad_logits
            # grad_b3 = grad_logits.sum(0)
            grad_W3 = gap.T @ grad_logits
            grad_b3 = grad_logits.sum(0)
            grad_gap = grad_logits @ W3.T       # (b, F)

            # GAP backprop: grad_a2[b,d,f] = grad_gap[b,f] / d
            grad_a2 = grad_gap[:, None, :] / d  # (b, d, F)
            grad_z2 = grad_a2 * (z2 > 0)        # (b, d, F)

            # Conv2 backprop
            # grad_W2[f2,f1,k] = sum_{b,d} a1_col[b,d,f1,k] * grad_z2[b,d,f2]
            grad_W2 = np.einsum('bdfk,bdf2->f2fk', a1_col, grad_z2)
            grad_b2 = grad_z2.sum(axis=(0,1))
            # grad_a1_col[b,d,f1,k] = sum_{f2} grad_z2[b,d,f2] * W2[f2,f1,k]
            grad_a1_col = np.einsum('bdf2,f2fk->bdfk', grad_z2, W2)

            # Col2im for grad_a1
            grad_a1 = np.zeros_like(a1)
            # grad_a1_col is (b, d, F, K) -> add to grad_a1[b, d:d+K, f1] for each position
            # Since we used sliding_window_view with pad, the indices align
            for k_off in range(K):
                grad_a1[:, k_off:k_off+d, :] += grad_a1_col[:, :, :, k_off]

            grad_z1 = grad_a1 * (z1 > 0)

            # Conv1 backprop
            grad_W1 = np.einsum('bdk,bdf->fk', x_col, grad_z1)
            grad_b1 = grad_z1.sum(axis=(0,1))

            grads = [grad_W1, grad_b1, grad_W2, grad_b2, grad_W3, grad_b3]

            # Adam update
            t = ep * (n // BATCH + 1) + s // BATCH + 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                gr = gr + L2 * p
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    # Magic, d, C, F, K
    out = struct.pack("<5i", 0x434E4E31, d, C, F, K)
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    out += W3.astype("<f4").tobytes()
    out += b3.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
 * 1D CNN: Conv1(8@5,pad=2) -> ReLU -> Conv2(8@5,pad=2) -> ReLU -> GAP -> Dense(2).
 * Weights: magic 0x434E4E31, d, C, F, K; float32 W1[F][K], b1[F], W2[F][F][K], b2[F], W3[F][C], b3[C]. */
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
    if (d != 64 || C != 2 || F != 8 || K != 5) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20L + 4L * (F*K + F + F*F*K + F + F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *W1 = p; p += F * K;
    const float *b1 = p; p += F;
    const float *W2 = p; p += F * F * K;
    const float *b2 = p; p += F;
    const float *W3 = p; p += F * C;
    const float *b3 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    int pad = K / 2;

    float *in_buf = malloc(d * sizeof(float));
    float *conv1_out = malloc(d * F * sizeof(float));
    float *conv2_out = malloc(d * F * sizeof(float));
    float *gap = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize input to [-1, 1]
        for (int j = 0; j < d; j++) in_buf[j] = (xi[j] - 127.5f) / 127.5f;

        // Conv1: (d, F)
        for (int t = 0; t < d; t++) {
            for (int f = 0; f < F; f++) {
                float sum = b1[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t - pad + kk;
                    float val = (idx >= 0 && idx < d) ? in_buf[idx] : 0.0f;
                    sum += val * W1[f * K + kk];
                }
                conv1_out[t * F + f] = sum > 0.0f ? sum : 0.0f; // ReLU
            }
        }

        // Conv2: (d, F)
        for (int t = 0; t < d; t++) {
            for (int f2 = 0; f2 < F; f2++) {
                float sum = b2[f2];
                for (int f1 = 0; f1 < F; f1++) {
                    for (int kk = 0; kk < K; kk++) {
                        int idx = t - pad + kk;
                        float val = (idx >= 0 && idx < d) ? conv1_out[idx * F + f1] : 0.0f;
                        sum += val * W2[(f2 * F + f1) * K + kk];
                    }
                }
                conv2_out[t * F + f2] = sum > 0.0f ? sum : 0.0f; // ReLU
            }
        }

        // Global average pool
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int t = 0; t < d; t++) sum += conv2_out[t * F + f];
            gap[f] = sum / d;
        }

        // Dense
        for (int c = 0; c < C; c++) {
            float sum = b3[c];
            for (int f = 0; f < F; f++) sum += gap[f] * W3[f * C + c];
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(in_buf); free(conv1_out); free(conv2_out); free(gap); free(logits);
    return 0;
}
```