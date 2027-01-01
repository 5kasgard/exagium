```hypothesis
Family: label-tconv1 (tiny 1D CNN with global max-pooling).
Why: Anomalies are temporal patterns (spikes, level shifts, frequency changes) that a linear per-position model misses.
A 3-tap conv with 8 filters captures local derivatives and oscillations; global max-pooling aggregates the
strongest anomaly response across the 64-sample window. The model has ~65k parameters (mostly the 64×256
normalization table), trains in seconds, and runs ~1600 FLOPs/item — comparable speed to label-linear.
Failure mode: If dev accuracy ≤ label-linear, the temporal inductive bias doesn't help for this quantization/noise level.
```
```python
"""label-tconv1: tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score → Conv1D(kernel=3, 8 filters, shared) → ReLU → GlobalMaxPool → Linear(8→2).
Exported as: magic(0x54434F4E), d, C, K, F; float32 norm[d][256], conv_w[F][K], conv_b[F], fc_w[C][F], fc_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1e-3, 1e-4, 64, 600000, 100
K, F = 3, 8  # kernel size, num filters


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
    rng = np.random.default_rng(SEED)

    # Per-position normalization (z-score)
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    norm = ((np.arange(256, dtype=np.float32) - mu[:, None]) / sd[:, None]).astype(np.float32)  # [d, 256]

    # Normalized input [n, d]
    Z = norm[np.arange(d), X.T].T  # [n, d]

    # Parameters
    conv_w = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    fc_w = (rng.uniform(-1, 1, (C, F)) * math.sqrt(6.0 / F)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)
    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Z.shape[0]
    steps = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    for _ in range(steps):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            bsz = z.shape[0]

            # Forward
            # Conv: [bsz, d, F] via im2col-ish
            z_pad = np.pad(z, ((0, 0), (1, 1)), mode='constant')  # [bsz, d+2]
            conv_out = np.zeros((bsz, d, F), np.float32)
            for k in range(K):
                conv_out += z_pad[:, k:k+d, None] * conv_w[None, None, :, k]
            conv_out += conv_b
            h = np.maximum(conv_out, 0)  # ReLU
            pool = h.max(axis=1)  # [bsz, F]
            logits = pool @ fc_w.T + fc_b  # [bsz, C]

            # Softmax + CE grad
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yy] -= 1.0
            grad_logits = (probs / bsz).astype(np.float32)

            # Backprop
            grad_fc_w = grad_logits.T @ pool + L2 * fc_w
            grad_fc_b = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ fc_w  # [bsz, F]

            # Maxpool gradient: only max position gets gradient
            grad_h = np.zeros_like(h)
            max_pos = h.argmax(axis=1)  # [bsz, F]
            for f in range(F):
                grad_h[np.arange(bsz), max_pos[:, f], f] = grad_pool[:, f]

            # ReLU gradient
            grad_conv = grad_h * (conv_out > 0)

            # Conv gradients
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = grad_conv.sum(axis=(0, 1))
            for k in range(K):
                grad_conv_w[:, k] = (z_pad[:, k:k+d, None] * grad_conv[:, :, None]).sum(axis=(0, 1))
            grad_conv_w += L2 * conv_w

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export
    magic = 0x54434F4E  # 'TCON'
    out = struct.pack("<5i", magic, d, C, K, F)
    out += norm.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-tconv1 inference: ./infer weights.bin in.rec N
 * 1D Conv(kernel=3, 8 filters) + ReLU + GlobalMaxPool + Linear(8->2). */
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
    if (nw < 20 || hd[0] != 0x54434F4E) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], K = hd[3], F = hd[4];
    if (d != 64 || C != 2 || K != 3 || F != 8) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20L + 4L * ((long)d * 256 + (long)F * K + F + (long)C * F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *norm = (const float *)(hd + 5);
    const float *conv_w = norm + (long)d * 256;
    const float *conv_b = conv_w + (long)F * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + (long)C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * d * F);
    float *pool = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) z[j] = norm[(long)j * 256 + xi[j]];

        // Conv + ReLU (with implicit padding=1, constant=0)
        for (int f = 0; f < F; f++) pool[f] = -INFINITY;
        for (int j = 0; j < d; j++) {
            for (int f = 0; f < F; f++) {
                float val = conv_b[f];
                // k=0: j-1
                if (j > 0) val += z[j - 1] * conv_w[(long)f * K + 0];
                // k=1: j
                val += z[j] * conv_w[(long)f * K + 1];
                // k=2: j+1
                if (j + 1 < d) val += z[j + 1] * conv_w[(long)f * K + 2];
                // ReLU
                if (val > 0.0f) {
                    if (val > pool[f]) pool[f] = val;
                }
            }
        }

        // FC
        for (int c = 0; c < C; c++) {
            logits[c] = fc_b[c];
            for (int f = 0; f < F; f++) logits[c] += pool[f] * fc_w[(long)c * F + f];
        }

        // Argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```