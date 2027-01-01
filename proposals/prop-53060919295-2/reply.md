```hypothesis
Family: anocnn (1D CNN on shared byte embeddings). The task is 64-sample quantized sinusoids with rare local anomalies (spike, level shift, frequency change). A translation-invariant CNN with a small shared embedding can learn the normal sinusoid pattern and detect deviations at any position, while being cheaper than per-position embeddings. If dev accuracy is below 0.975 or instructions per item exceed 60k, the approach fails.
```

```python
"""anocnn: 1D CNN with shared byte embedding for anomaly detection.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: Embedding(256->E) -> Conv1d(E, C1, k=3, pad=1) -> ReLU -> Conv1d(C1, C2, k=3, pad=1) -> ReLU -> GlobalAvgPool -> Linear(C2, 2).
Hyperparameters fixed: E=4, C1=8, C2=8, kernel=3, lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights layout (little-endian): magic(0x414E4F43), version(1), E, C1, C2, C; then float32 arrays in order:
emb[256*E], conv1_w[C1*E*3], conv1_b[C1], conv2_w[C2*C1*3], conv2_b[C2], fc_w[2*C2], fc_b[2]."""
import json, math, struct, sys

import numpy as np

E, C1, C2, K = 4, 8, 8, 3
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x414E4F43  # "ANOC"
VERSION = 1


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def im2col(x, k):  # x: (B, Cin, L) -> (B*L, Cin*k)
    B, Cin, L = x.shape
    pad = k // 2
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad)), mode='constant')
    cols = np.lib.stride_tricks.as_strided(
        xp, shape=(B, L, Cin, k),
        strides=(xp.strides[0], xp.strides[2], xp.strides[1], xp.strides[2]),
        writeable=False
    )
    return cols.reshape(B * L, Cin * k)


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, L = X_bytes.shape
    assert L == 64

    rng = np.random.default_rng(SEED)
    # init
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    conv1_w = (rng.uniform(-1, 1, (C1, E * K)) * math.sqrt(6.0 / (E * K))).astype(np.float32)
    conv1_b = np.zeros(C1, np.float32)
    conv2_w = (rng.uniform(-1, 1, (C2, C1 * K)) * math.sqrt(6.0 / (C1 * K))).astype(np.float32)
    conv2_b = np.zeros(C2, np.float32)
    fc_w = (rng.uniform(-1, 1, (2, C2)) * math.sqrt(6.0 / C2)).astype(np.float32)
    fc_b = np.zeros(2, np.float32)
    params = [emb, conv1_w, conv1_b, conv2_w, conv2_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X_bytes[idx]  # (B, L)
            yy = y[idx]
            B = len(idx)

            # forward
            x_emb = emb[xb].transpose(0, 2, 1)  # (B, E, L)
            col1 = im2col(x_emb, K)  # (B*L, E*K)
            conv1_out = (col1 @ conv1_w.T + conv1_b).reshape(B, L, C1).transpose(0, 2, 1)  # (B, C1, L)
            relu1 = np.maximum(conv1_out, 0)
            col2 = im2col(relu1, K)
            conv2_out = (col2 @ conv2_w.T + conv2_b).reshape(B, L, C2).transpose(0, 2, 1)  # (B, C2, L)
            relu2 = np.maximum(conv2_out, 0)
            pool = relu2.mean(axis=2)  # (B, C2)
            logits = pool @ fc_w.T + fc_b  # (B, 2)

            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = probs / B  # (B, 2)

            # backward
            grad_fc_w = grad_logits.T @ pool + L2 * fc_w
            grad_fc_b = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ fc_w  # (B, C2)
            grad_relu2 = grad_pool[:, :, None] * (relu2 > 0)  # (B, C2, L)
            grad_conv2_out = grad_relu2.transpose(0, 2, 1).reshape(B * L, C2)  # (B*L, C2)
            grad_conv2_w = grad_conv2_out.T @ col2 + L2 * conv2_w
            grad_conv2_b = grad_conv2_out.sum(axis=0)
            grad_col2 = grad_conv2_out @ conv2_w  # (B*L, C1*K)
            grad_relu1 = grad_col2.reshape(B, L, C1, K).sum(axis=3).transpose(0, 2, 1)  # (B, C1, L)
            grad_conv1_out = grad_relu1 * (conv1_out > 0)
            grad_col1 = grad_conv1_out.transpose(0, 2, 1).reshape(B * L, C1) @ conv2_w[:, :C1*K].reshape(C2, C1, K).transpose(1, 0, 2).reshape(C1, C2*K)
            # Actually need full conv2_w for grad_col1? Wait, conv2_w is (C2, C1*K). grad_col2 is (B*L, C1*K) = grad_conv2_out @ conv2_w.
            # We already computed grad_col2. Now backprop through first im2col.
            grad_col1 = grad_col2  # (B*L, C1*K) but we need (B*L, E*K) for emb grad? No, conv1_w is (C1, E*K). grad_conv1_out is (B, C1, L).
            # Let's recompute properly:
            # conv1_out = col1 @ conv1_w.T + conv1_b, where col1 is (B*L, E*K)
            # grad_conv1_out is (B, C1, L) -> reshape to (B*L, C1)
            grad_conv1_flat = grad_conv1_out.transpose(0, 2, 1).reshape(B * L, C1)
            grad_conv1_w = grad_conv1_flat.T @ col1 + L2 * conv1_w
            grad_conv1_b = grad_conv1_flat.sum(axis=0)
            grad_col1 = grad_conv1_flat @ conv1_w  # (B*L, E*K)
            # Now grad_col1 needs to be scattered back to emb gradients.
            # col1 came from x_emb (B, E, L) via im2col. We can accumulate grad_emb by iterating or using a scatter-add.
            # Since E=4, K=3, L=64, B<=64, we can do a simple loop for clarity and determinism.
            grad_emb = np.zeros_like(emb)
            grad_x_emb = np.zeros((B, E, L), np.float32)
            # col1[b*L + l, e*K + k] = x_emb[b, e, l + k - pad]
            pad = K // 2
            for b in range(B):
                for l in range(L):
                    row = grad_col1[b * L + l]
                    for e in range(E):
                        for kk in range(K):
                            grad_x_emb[b, e, l + kk - pad] += row[e * K + kk]
            # Now grad_x_emb[b, e, l] contributes to emb[xb[b, l], e]
            for b in range(B):
                for l in range(L):
                    byte_val = xb[b, l]
                    grad_emb[byte_val] += grad_x_emb[b, :, l]

            grads = [grad_emb, grad_conv1_w, grad_conv1_b, grad_conv2_w, grad_conv2_b, grad_fc_w, grad_fc_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights
    out = struct.pack("<5i", MAGIC, VERSION, E, C1, C2, 2)
    for arr in params:
        out += arr.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* anocnn inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1).
 * Weights format: magic(0x414E4F43), version, E, C1, C2, C; then float32 arrays:
 * emb[256*E], conv1_w[C1*E*3], conv1_b[C1], conv2_w[C2*C1*3], conv2_b[C2], fc_w[2*C2], fc_b[2]. */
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
    if (nw < 24 || hd[0] != 0x414E4F43 || hd[1] != 1) { fprintf(stderr, "bad weights\n"); return 3; }
    int E = hd[2], C1 = hd[3], C2 = hd[4], C = hd[5];
    if (C != 2 || E != 4 || C1 != 8 || C2 != 8) { fprintf(stderr, "unsupported dims\n"); return 3; }
    const int K = 3, L = 64, pad = 1;
    long expected = 24L + 4L * (256L*E + C1*E*K + C1 + C2*C1*K + C2 + 2*C2 + 2);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *conv1_w = emb + 256 * E;
    const float *conv1_b = conv1_w + C1 * E * K;
    const float *conv2_w = conv1_b + C1;
    const float *conv2_b = conv2_w + C2 * C1 * K;
    const float *fc_w = conv2_b + C2;
    const float *fc_b = fc_w + 2 * C2;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *buf1 = malloc(sizeof(float) * C1 * L);
    float *buf2 = malloc(sizeof(float) * C2 * L);
    float *pool = malloc(sizeof(float) * C2);
    float *logits = malloc(sizeof(float) * 2);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Embedding lookup: xi[64] -> emb[64][E] -> buf1[E][L] (we'll store as E x L)
        // Actually we need conv1 input as E channels x L. We'll fill buf1 as C1 x L after conv1.
        // First, compute conv1 directly from embedded input.
        // We'll do im2col on the fly: for each position l, compute conv1 output for all C1 filters.
        for (int c1 = 0; c1 < C1; c1++) {
            const float *w = conv1_w + c1 * E * K;
            float b = conv1_b[c1];
            for (int l = 0; l < L; l++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    int idx = l + kk - pad;
                    if (idx >= 0 && idx < L) {
                        unsigned char byte_val = xi[idx];
                        const float *e = emb + byte_val * E;
                        for (int e = 0; e < E; e++) {
                            sum += e[e] * w[e * K + kk];
                        }
                    }
                }
                buf1[c1 * L + l] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // Conv2 on buf1 (C1 channels) -> buf2 (C2 channels)
        for (int c2 = 0; c2 < C2; c2++) {
            const float *w = conv2_w + c2 * C1 * K;
            float b = conv2_b[c2];
            for (int l = 0; l < L; l++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    int idx = l + kk - pad;
                    if (idx >= 0 && idx < L) {
                        for (int c1 = 0; c1 < C1; c1++) {
                            sum += buf1[c1 * L + idx] * w[c1 * K + kk];
                        }
                    }
                }
                buf2[c2 * L + l] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // Global average pooling
        for (int c2 = 0; c2 < C2; c2++) {
            float sum = 0;
            for (int l = 0; l < L; l++) sum += buf2[c2 * L + l];
            pool[c2] = sum / L;
        }

        // FC
        for (int c = 0; c < 2; c++) {
            float sum = fc_b[c];
            for (int c2 = 0; c2 < C2; c2++) {
                sum += pool[c2] * fc_w[c * C2 + c2];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }

    free(buf1); free(buf2); free(pool); free(logits);
    return 0;
}
```