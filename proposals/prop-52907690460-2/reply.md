```hypothesis
Family: label-conv1d. A 1D convolutional network with shared byte embeddings, positional embeddings, a single convolutional layer (kernel=3, 16 filters), global average pooling, and a linear output. It captures local temporal patterns (spikes, level shifts, frequency changes) that a linear model misses. If dev accuracy does not exceed label-linear, the anomalies may be too global or the model capacity too low for the noise level.
```

```python
"""label-conv1d: 1D convolutional anomaly detector.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: shared byte embedding (256x16) + positional embedding (64x16) -> conv1d (kernel=3, 16 filters, ReLU) -> global avg pool -> linear (2 classes).
Exported weights: magic 0x434E5631, d, E, kernel, filters, C; float32 arrays in order: emb, pos_emb, conv_w, conv_b, out_w, out_b.
"""
import json, math, struct, sys

import numpy as np

# Hyperparameters
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
E = 16          # embedding dimension
KERNEL = 3
FILTERS = 16
MAGIC = 0x434E5631  # 'CNV1'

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
    d = X.shape[1]
    C = card["classes"]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    emb = rng.normal(0, 0.1, (256, E)).astype(np.float32)
    pos_emb = rng.normal(0, 0.1, (d, E)).astype(np.float32)
    conv_w = rng.normal(0, math.sqrt(2.0 / (E * KERNEL)), (FILTERS, E, KERNEL)).astype(np.float32)
    conv_b = np.zeros(FILTERS, np.float32)
    out_w = rng.normal(0, math.sqrt(2.0 / FILTERS), (FILTERS, C)).astype(np.float32)
    out_b = np.zeros(C, np.float32)

    params = [emb, pos_emb, conv_w, conv_b, out_w, out_b]
    param_names = ['emb', 'pos_emb', 'conv_w', 'conv_b', 'out_w', 'out_b']
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    steps_per_epoch = (n + BATCH - 1) // BATCH
    max_steps = min(MAX_EPOCHS * steps_per_epoch, math.ceil(SAMPLES / BATCH))

    t = 0
    for step in range(max_steps):
        if step % steps_per_epoch == 0:
            order = rng.permutation(n)
        batch_idx = order[(step % steps_per_epoch) * BATCH : (step % steps_per_epoch + 1) * BATCH]
        xb = X[batch_idx]          # (B, d)
        yb = y[batch_idx]          # (B,)
        B = xb.shape[0]

        # Forward
        # Embedding lookup: (B, d, E)
        x_emb = emb[xb] + pos_emb[None, :, :]
        # Pad for conv1d (kernel=3, padding=1)
        x_pad = np.pad(x_emb, ((0,0),(1,1),(0,0)), mode='constant')  # (B, d+2, E)
        # Conv1d
        conv_out = np.zeros((B, d, FILTERS), np.float32)
        for k in range(KERNEL):
            w = conv_w[:, :, k].T  # (E, FILTERS)
            conv_out += x_pad[:, k:k+d, :] @ w
        conv_out += conv_b
        relu_out = np.maximum(conv_out, 0)
        # Global average pooling
        pooled = relu_out.mean(axis=1)  # (B, FILTERS)
        # Output layer
        logits = pooled @ out_w + out_b  # (B, C)
        # Softmax + cross-entropy
        logits_max = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - logits_max)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        # Loss (not used for backprop directly)
        # Backward
        dlogits = probs
        dlogits[np.arange(B), yb] -= 1.0
        dlogits /= B

        # Output layer gradients
        dout_w = pooled.T @ dlogits
        dout_b = dlogits.sum(axis=0)
        dpooled = dlogits @ out_w.T  # (B, FILTERS)

        # Pooling gradient
        drelu = dpooled[:, None, :] / d  # (B, d, FILTERS)

        # ReLU gradient
        dconv = drelu * (conv_out > 0)

        # Conv gradients
        dconv_b = dconv.sum(axis=(0,1))
        dconv_w = np.zeros_like(conv_w)
        for k in range(KERNEL):
            # dconv_w[:, :, k] = (dconv.transpose(2,0,1) @ x_pad[:, k:k+d, :]).transpose(1,0)
            dconv_w[:, :, k] = (dconv.transpose(2,0,1) @ x_pad[:, k:k+d, :]).transpose(1,0)

        # Gradient wrt padded input
        dpadded = np.zeros_like(x_pad)
        for k in range(KERNEL):
            dpadded[:, k:k+d, :] += dconv @ conv_w[:, :, k]  # (B, d, FILTERS) @ (FILTERS, E) -> (B, d, E)

        # Remove padding
        dx_emb = dpadded[:, 1:d+1, :]  # (B, d, E)

        # Embedding gradients
        demb = np.zeros_like(emb)
        np.add.at(demb, xb.ravel(), dx_emb.reshape(-1, E))
        dpos_emb = dx_emb.sum(axis=0)

        # L2 regularization gradients
        demb += L2 * emb
        dpos_emb += L2 * pos_emb
        dconv_w += L2 * conv_w
        dconv_b += L2 * conv_b
        dout_w += L2 * out_w
        dout_b += L2 * out_b

        grads = [demb, dpos_emb, dconv_w, dconv_b, dout_w, dout_b]

        # Adam update
        t += 1
        for i, (p, gr) in enumerate(zip(params, grads)):
            m, v = state[i]
            m *= 0.9; m += 0.1 * gr
            v *= 0.999; v += 0.001 * gr * gr
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    total_floats = (256*E + d*E + FILTERS*E*KERNEL + FILTERS + FILTERS*C + C)
    expected_size = 4*6 + 4*total_floats  # 6 int32 headers + floats
    out = struct.pack("<6i", MAGIC, d, E, KERNEL, FILTERS, C)
    out += emb.astype("<f4").tobytes()
    out += pos_emb.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += out_w.astype("<f4").tobytes()
    out += out_b.astype("<f4").tobytes()
    assert len(out) == expected_size, f"size mismatch {len(out)} vs {expected_size}"
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Each input record: 64 bytes. Output: one byte class (0/1).
 * Weights format: magic 0x434E5631, d, E, kernel, filters, C (all int32).
 * Then float32 arrays: emb[256][E], pos_emb[d][E], conv_w[filters][E][kernel], conv_b[filters], out_w[filters][C], out_b[C].
 */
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
    if (nw < 24 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], kernel = hd[3], filters = hd[4], C = hd[5];
    if (d != 64 || E != 16 || kernel != 3 || filters != 16 || C != 2) {
        fprintf(stderr, "unexpected dimensions\n"); return 3;
    }
    long total_floats = 256L*E + d*E + filters*E*kernel + filters + filters*C + C;
    if (nw != 24 + 4*total_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *pos_emb = emb + 256*E;
    const float *conv_w = pos_emb + d*E;
    const float *conv_b = conv_w + filters*E*kernel;
    const float *out_w = conv_b + filters;
    const float *out_b = out_w + filters*C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Temporary buffers
    float x_emb[64][16];
    float conv_out[64][16];
    float pooled[16];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding + positional
        for (int t = 0; t < d; t++) {
            const float *e = emb + xi[t] * E;
            const float *pe = pos_emb + t * E;
            for (int j = 0; j < E; j++) x_emb[t][j] = e[j] + pe[j];
        }

        // Conv1d with padding=1 (kernel=3)
        for (int t = 0; t < d; t++) {
            for (int f = 0; f < filters; f++) conv_out[t][f] = conv_b[f];
        }
        for (int kk = 0; kk < kernel; kk++) {
            for (int t = 0; t < d; t++) {
                int tp = t + kk - 1; // padded index
                if (tp >= 0 && tp < d) {
                    for (int f = 0; f < filters; f++) {
                        float sum = 0.0f;
                        for (int j = 0; j < E; j++) {
                            sum += x_emb[tp][j] * conv_w[(f*E + j)*kernel + kk];
                        }
                        conv_out[t][f] += sum;
                    }
                }
            }
        }

        // ReLU and accumulate for pooling
        for (int f = 0; f < filters; f++) pooled[f] = 0.0f;
        for (int t = 0; t < d; t++) {
            for (int f = 0; f < filters; f++) {
                float v = conv_out[t][f];
                if (v < 0) v = 0;
                pooled[f] += v;
            }
        }
        for (int f = 0; f < filters; f++) pooled[f] /= d;

        // Output layer
        for (int c = 0; c < C; c++) logits[c] = out_b[c];
        for (int f = 0; f < filters; f++) {
            for (int c = 0; c < C; c++) logits[c] += pooled[f] * out_w[f*C + c];
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```