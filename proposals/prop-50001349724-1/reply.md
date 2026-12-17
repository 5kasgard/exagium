```hypothesis
Family: label-cnn1d (1D convolutional network with per-position byte embeddings).
Why: The anomaly windows are short time series (64 steps) where anomalies are local patterns (spikes, level shifts, frequency changes). A 1D CNN can capture such local temporal dependencies better than a linear model, while staying small and fast. Per-position embeddings preserve the non-stationary statistics of each time step.
Failure signal: If dev accuracy does not exceed label-linear by at least 0.5% (absolute), or if CPU cost per item more than doubles, the family does not justify its complexity.
```

```python
"""label-cnn1d: 1D CNN with per-position byte embeddings for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: 64 positions, each byte -> 8-d embedding (shared across positions? no, per-position).
Conv1d: 16 filters, kernel 3, padding same, ReLU. Global max pooling over time.
FC: 16 -> 2. Trained with Adam, L2 1e-4, batch 64, epochs min(100, ceil(600000/n)).
Weights layout (little-endian):
  int32 magic=0x434E4E31, d=64, E=8, F=16, K=3, C=2
  float32 embed[d*256*E]         (position-major, then byte, then channel)
  float32 W_conv[F*E*K]          (filter-major, then in-channel, then kernel)
  float32 b_conv[F]
  float32 W_fc[F*C]              (row-major: filter x class)
  float32 b_fc[C]
"""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters (chosen a priori for the task's tuning split)
E = 8          # embedding dimension per position
F = 16         # number of convolutional filters
K = 3          # kernel size (odd, padding same)
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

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
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # --- Initialize parameters ---
    # Embedding: (d, 256, E)
    embed = (rng.normal(0, 0.01, (d, 256, E))).astype(np.float32)
    # Conv weights: (F, E, K) - He init for ReLU
    W_conv = (rng.normal(0, math.sqrt(2.0 / (E * K)), (F, E, K))).astype(np.float32)
    b_conv = np.zeros(F, dtype=np.float32)
    # FC weights: (F, C) - Xavier
    W_fc = (rng.uniform(-math.sqrt(6.0 / (F + C)), math.sqrt(6.0 / (F + C)), (F, C))).astype(np.float32)
    b_fc = np.zeros(C, dtype=np.float32)

    params = [embed, W_conv, b_conv, W_fc, b_fc]
    # Adam state: (m, v) for each param
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Precompute flat embedding for fast lookup: (d*256, E)
    embed_flat = embed.reshape(d * 256, E)
    # Position offsets for flat indexing
    pos_offset = np.arange(d, dtype=np.int32) * 256  # (d,)

    # Reshape W_conv for matrix multiply: (F, E*K)
    W_conv_mat = W_conv.reshape(F, E * K)

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = Xb.shape[0]

            # --- Forward ---
            # Embedding lookup: (B, d, E)
            flat_idx = Xb + pos_offset[None, :]   # (B, d)
            emb = embed_flat[flat_idx]            # (B, d, E)

            # Pad for same convolution: (B, d+2, E)
            padded = np.pad(emb, ((0,0),(1,1),(0,0)), mode='constant')
            # Extract patches: (B, d, E*K)
            patches = np.empty((B, d, E * K), dtype=np.float32)
            for k in range(K):
                patches[:, :, k*E:(k+1)*E] = padded[:, k:k+d, :]

            # Convolution: (B, d, F)
            conv_out = patches @ W_conv_mat.T + b_conv  # (B, d, F)
            relu_out = np.maximum(conv_out, 0)

            # Global max pooling over time: (B, F)
            pooled = np.max(relu_out, axis=1)

            # FC: (B, C)
            scores = pooled @ W_fc + b_fc

            # Softmax cross-entropy
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            # Loss (not needed for grad, but could monitor)
            # loss = -np.log(probs[np.arange(B), yb] + 1e-12).mean()

            # --- Backward ---
            # Gradient on scores: (B, C)
            dscores = probs.astype(np.float32)
            dscores[np.arange(B), yb] -= 1.0
            dscores /= B

            # FC gradients
            dW_fc = pooled.T @ dscores + L2 * W_fc
            db_fc = dscores.sum(axis=0)

            # Pooled gradient: (B, F)
            dpooled = dscores @ W_fc.T

            # Max pooling backward: need argmax positions
            # We saved relu_out (B, d, F). For each batch and filter, find max over d.
            # Since we need gradient only at max positions, we can create a mask.
            # For simplicity, we recompute argmax (could store during forward).
            argmax = np.argmax(relu_out, axis=1)  # (B, F)
            # Create gradient for relu_out: (B, d, F)
            drelu = np.zeros_like(relu_out)
            # Scatter dpooled to argmax positions
            b_idx = np.arange(B)[:, None]   # (B,1)
            f_idx = np.arange(F)[None, :]   # (1,F)
            drelu[b_idx, argmax, f_idx] = dpooled

            # ReLU backward
            dconv = drelu * (conv_out > 0)

            # Convolution backward: dconv (B, d, F)
            # Gradient for W_conv_mat: (F, E*K)
            # patches (B, d, E*K), dconv (B, d, F)
            dW_conv_mat = dconv.transpose(2, 0, 1).reshape(F, -1) @ patches.reshape(-1, E*K)  # (F, E*K)
            dW_conv_mat = dW_conv_mat.reshape(F, E*K) + L2 * W_conv_mat
            db_conv = dconv.sum(axis=(0,1))

            # Gradient for patches: (B, d, E*K)
            dpatches = dconv @ W_conv_mat  # (B, d, E*K)

            # Gradient for padded embeddings: (B, d+2, E)
            dpadded = np.zeros((B, d+2, E), dtype=np.float32)
            for k in range(K):
                dpadded[:, k:k+d, :] += dpatches[:, :, k*E:(k+1)*E]

            # Remove padding
            demb = dpadded[:, 1:1+d, :]  # (B, d, E)

            # Embedding gradient: scatter to embed_flat
            demb_flat = demb.reshape(-1, E)           # (B*d, E)
            flat_idx_flat = flat_idx.reshape(-1)      # (B*d,)
            # Use np.add.at for accumulation (since multiple positions can map to same embedding row)
            dembed_flat = np.zeros_like(embed_flat)
            np.add.at(dembed_flat, flat_idx_flat, demb_flat)
            dembed_flat += L2 * embed_flat
            dembed = dembed_flat.reshape(d, 256, E)

            # --- Adam update ---
            grads = [dembed, dW_conv_mat.reshape(F, E, K), db_conv, dW_fc, db_fc]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

            # Update views after in-place param changes
            embed_flat = embed.reshape(d * 256, E)
            W_conv_mat = W_conv.reshape(F, E * K)

    # --- Write weights ---
    # Header: magic, d, E, F, K, C
    header = struct.pack("<6i", 0x434E4E31, d, E, F, K, C)
    # Embed: (d, 256, E) -> flatten C order
    embed_bytes = embed.astype("<f4").tobytes()
    # W_conv: (F, E, K) -> flatten C order
    W_conv_bytes = W_conv.astype("<f4").tobytes()
    b_conv_bytes = b_conv.astype("<f4").tobytes()
    # W_fc: (F, C) -> flatten C order
    W_fc_bytes = W_fc.astype("<f4").tobytes()
    b_fc_bytes = b_fc.astype("<f4").tobytes()

    out = header + embed_bytes + W_conv_bytes + b_conv_bytes + W_fc_bytes + b_fc_bytes
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Each input record is 64 bytes. Output is one byte (class 0 or 1).
 * Weights format: see train.py. */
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
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], K = hd[4], C = hd[5];
    if (d != 64 || E != 8 || F != 16 || K != 3 || C != 2) {
        fprintf(stderr, "unexpected dimensions: d=%d E=%d F=%d K=%d C=%d\n", d, E, F, K, C);
        return 3;
    }
    // Expected weight size:
    // embed: d*256*E floats
    // W_conv: F*E*K floats
    // b_conv: F floats
    // W_fc: F*C floats
    // b_fc: C floats
    long expected_floats = (long)d * 256 * E + (long)F * E * K + F + (long)F * C + C;
    long expected_bytes = 24 + expected_floats * 4;
    if (nw != expected_bytes) {
        fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected_bytes);
        return 3;
    }

    const float *embed = (const float *)(hd + 6);
    const float *W_conv = embed + (long)d * 256 * E;
    const float *b_conv = W_conv + (long)F * E * K;
    const float *W_fc = b_conv + F;
    const float *b_fc = W_fc + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Temporary buffers
    float *emb = (float *)malloc(sizeof(float) * d * E);      // (d, E)
    float *padded = (float *)malloc(sizeof(float) * (d + 2) * E);
    float *conv_out = (float *)malloc(sizeof(float) * d * F);
    float *pooled = (float *)malloc(sizeof(float) * F);
    float *scores = (float *)malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup: for each position j, copy embed[j][xi[j]][:] into emb[j][:]
        for (int j = 0; j < d; j++) {
            const float *src = embed + ((long)j * 256 + xi[j]) * E;
            float *dst = emb + (long)j * E;
            memcpy(dst, src, E * sizeof(float));
        }

        // Pad with zeros: padded[0] and padded[d+1] are zero
        memset(padded, 0, (d + 2) * E * sizeof(float));
        for (int j = 0; j < d; j++) {
            memcpy(padded + (long)(j + 1) * E, emb + (long)j * E, E * sizeof(float));
        }

        // Convolution + ReLU
        // For each filter f, each position p (0..d-1), compute dot product over kernel
        for (int f = 0; f < F; f++) {
            const float *wf = W_conv + (long)f * E * K;
            for (int p = 0; p < d; p++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    const float *patch = padded + (long)(p + kk) * E;
                    const float *wk = wf + (long)kk * E;
                    for (int c = 0; c < E; c++) {
                        sum += patch[c] * wk[c];
                    }
                }
                conv_out[(long)p * F + f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global max pooling over time for each filter
        for (int f = 0; f < F; f++) {
            float maxv = -INFINITY;
            for (int p = 0; p < d; p++) {
                float v = conv_out[(long)p * F + f];
                if (v > maxv) maxv = v;
            }
            pooled[f] = maxv;
        }

        // Fully connected
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int f = 0; f < F; f++) {
                sum += pooled[f] * W_fc[(long)f * C + c];
            }
            scores[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (scores[c] > scores[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }

    free(emb); free(padded); free(conv_out); free(pooled); free(scores);
    return 0;
}
```