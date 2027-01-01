```hypothesis
Family: label-cnn1d (1D CNN with shared embedding, kernel=3, 8 channels, global average pooling, linear head).
Why: Anomalies are local temporal patterns (spike, level shift, frequency change) that a linear per-position model cannot capture; a small 1D CNN with shared embedding learns translation-invariant detectors for these patterns while staying extremely lightweight (≈2.3k parameters).
Failure signal: If dev accuracy does not exceed label-linear by ≥0.5% or if instructions per item exceed 2× label-linear, the family is not justified.
```

```python
"""label-cnn1d: 1D CNN with shared embedding for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Architecture: shared embedding (256→D), 1D conv (D→K, kernel=3, padding=1), ReLU, global average pooling, linear (K→2).
Exported weights: magic 0x434E4E31, D, K, kernel_size; float32 embedding[256][D], conv_w[K][D][3], conv_b[K], lin_w[2][K], lin_b[2]."""
import json, math, struct, sys

import numpy as np

D, K, KERNEL = 8, 8, 3
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
PAD = KERNEL // 2  # 1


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
    n, L = X.shape  # L = 64
    rng = np.random.default_rng(SEED)

    # Parameters
    emb = (rng.uniform(-1, 1, (256, D)) * math.sqrt(6.0 / 256)).astype(np.float32)
    conv_w = (rng.uniform(-1, 1, (K, D, KERNEL)) * math.sqrt(6.0 / (D * KERNEL))).astype(np.float32)
    conv_b = np.zeros(K, np.float32)
    lin_w = (rng.uniform(-1, 1, (C, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)
    params = [emb, conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # Forward
            e = emb[xb]  # (bsz, L, D)
            # Convolution with padding=1
            conv_out = np.zeros((bsz, L, K), np.float32)
            for k in range(K):
                for d in range(D):
                    for ki in range(KERNEL):
                        pos = ki - PAD
                        if pos < 0:
                            src = e[:, :L + pos, d]
                            dst = conv_out[:, -pos:, k]
                        elif pos > 0:
                            src = e[:, pos:, d]
                            dst = conv_out[:, :-pos, k]
                        else:
                            src = e[:, :, d]
                            dst = conv_out[:, :, k]
                        dst += src * conv_w[k, d, ki]
            conv_out += conv_b
            h = np.maximum(conv_out, 0)  # ReLU
            pooled = h.mean(axis=1)  # (bsz, K)
            logits = pooled @ lin_w.T + lin_b  # (bsz, C)

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yb] -= 1.0
            grad_logits = (probs / bsz).astype(np.float32)  # (bsz, C)

            # Backward
            grad_lin_w = grad_logits.T @ pooled + L2 * lin_w
            grad_lin_b = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ lin_w  # (bsz, K)

            grad_h = grad_pooled[:, None, :] / L  # (bsz, 1, K)
            grad_h = np.broadcast_to(grad_h, (bsz, L, K)) * (h > 0)  # ReLU grad

            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = grad_h.sum(axis=(0, 1))
            grad_emb = np.zeros_like(emb)

            for k in range(K):
                for d in range(D):
                    for ki in range(KERNEL):
                        pos = ki - PAD
                        if pos < 0:
                            gh = grad_h[:, -pos:, k]
                            ex = e[:, :L + pos, d]
                        elif pos > 0:
                            gh = grad_h[:, :-pos, k]
                            ex = e[:, pos:, d]
                        else:
                            gh = grad_h[:, :, k]
                            ex = e[:, :, d]
                        grad_conv_w[k, d, ki] = (gh * ex).sum() + L2 * conv_w[k, d, ki]
                        # Accumulate embedding gradients
                        if pos < 0:
                            grad_emb[xb[:, :L + pos], d] += (gh * conv_w[k, d, ki]).sum(axis=1)
                        elif pos > 0:
                            grad_emb[xb[:, pos:], d] += (gh * conv_w[k, d, ki]).sum(axis=1)
                        else:
                            grad_emb[xb, d] += (gh * conv_w[k, d, ki]).sum(axis=1)

            grads = [grad_emb, grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    out = struct.pack("<4i", 0x434E4E31, D, K, KERNEL)
    out += emb.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += lin_w.astype("<f4").tobytes()
    out += lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights format: magic(0x434E4E31), D, K, kernel(=3); float32 embedding[256][D], conv_w[K][D][3], conv_b[K], lin_w[2][K], lin_b[2]. */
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
    if (nw < 16 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int D = hd[1], K = hd[2], KERNEL = hd[3];
    if (KERNEL != 3 || D <= 0 || K <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    const int L = 64, PAD = 1, C = 2;
    long expected = 16L + 4L * (256L * D + (long)K * D * KERNEL + K + (long)C * K + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *embedding = p; p += 256 * D;
    const float *conv_w = p; p += (long)K * D * KERNEL;
    const float *conv_b = p; p += K;
    const float *lin_w = p; p += (long)C * K;
    const float *lin_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *emb_seq = malloc(sizeof(float) * L * D);
    float *conv_out = malloc(sizeof(float) * L * K);
    float *pooled = malloc(sizeof(float) * K);
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != L) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, L); return 3; }

        // Embedding lookup
        for (int t = 0; t < L; t++) {
            const float *e = embedding + xi[t] * D;
            memcpy(emb_seq + t * D, e, sizeof(float) * D);
        }

        // Convolution with padding=1
        for (int t = 0; t < L; t++) {
            for (int ck = 0; ck < K; ck++) {
                float sum = conv_b[ck];
                for (int ki = 0; ki < KERNEL; ki++) {
                    int src_t = t + ki - PAD;
                    if (src_t >= 0 && src_t < L) {
                        const float *w = conv_w + ((ck * D + 0) * KERNEL + ki);
                        const float *e = emb_seq + src_t * D;
                        for (int d = 0; d < D; d++) sum += e[d] * w[d * KERNEL];
                    }
                }
                conv_out[t * K + ck] = sum > 0.0f ? sum : 0.0f; // ReLU
            }
        }

        // Global average pooling
        for (int ck = 0; ck < K; ck++) {
            float sum = 0.0f;
            for (int t = 0; t < L; t++) sum += conv_out[t * K + ck];
            pooled[ck] = sum / L;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int ck = 0; ck < K; ck++) sum += pooled[ck] * lin_w[c * K + ck];
            logits[c] = sum;
        }

        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```