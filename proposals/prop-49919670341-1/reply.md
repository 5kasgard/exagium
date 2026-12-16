```hypothesis
Family: label-cnn1d (1D convolutional network with byte/positional embeddings).
Why: Anomalies are local perturbations (spikes, level shifts, frequency changes) in a 64-sample sinusoid. A small 1D CNN with shared filters can detect these local patterns more effectively than a linear per-position model, while keeping inference cost low due to weight sharing and small embedding size.
Failure signal: If dev accuracy does not exceed label-linear by at least 0.5% or inference cost per item exceeds label-linear by >20%, the architecture is not a good fit.
```

```python
"""label-cnn1d: 1D CNN with byte/positional embeddings for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy only.
Architecture:
  byte_emb: 256 x E, pos_emb: 64 x E, sum -> (64, E)
  conv1d: F filters, kernel K=3, padding=1, ReLU -> (64, F)
  global average pool -> (F)
  linear: F -> 2 classes
Hyperparameters: E=8, F=16, K=3. Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights format (float32, little-endian):
  magic(0x434E4E31), d, E, F, K, C
  byte_emb[256*E], pos_emb[64*E], conv_w[F*K*E], conv_b[F], lin_w[F*C], lin_b[C]
"""
import json, math, struct, sys

import numpy as np

E, F, K = 8, 16, 3
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
C = 2  # binary classification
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
    assert d == 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Initialize parameters
    byte_emb = rng.normal(0, 0.01, (256, E)).astype(np.float32)
    pos_emb = rng.normal(0, 0.01, (d, E)).astype(np.float32)
    conv_w = rng.normal(0, math.sqrt(2.0 / (K * E)), (F, K, E)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    lin_w = rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [byte_emb, pos_emb, conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Precompute padded positions for convolution (indices for kernel)
    # For each output position j (0..63), kernel indices are j-1, j, j+1 with zero padding.
    # We'll implement convolution via im2col for vectorization.
    def im2col(emb_seq):  # emb_seq: (B, d, E)
        B = emb_seq.shape[0]
        # pad with zeros on both sides
        padded = np.pad(emb_seq, ((0,0),(1,1),(0,0)), mode='constant')
        # create windows: (B, d, K, E)
        windows = np.lib.stride_tricks.sliding_window_view(padded, (K, E), axis=(1,2))
        # windows shape: (B, d, 1, K, E) -> squeeze
        return windows.reshape(B, d, K, E)

    def forward(batch_idx):
        # batch_idx: (B, d) uint8
        B = batch_idx.shape[0]
        # embedding lookup
        x_emb = byte_emb[batch_idx]  # (B, d, E)
        x_emb += pos_emb[None, :, :]  # add positional embedding
        # convolution
        windows = im2col(x_emb)  # (B, d, K, E)
        # conv: (B, d, F) = sum_{k,e} windows * conv_w[f,k,e] + conv_b[f]
        conv_out = np.einsum('bdke,fke->bdf', windows, conv_w) + conv_b
        # ReLU
        hidden = np.maximum(conv_out, 0)
        # global average pooling
        pooled = hidden.mean(axis=1)  # (B, F)
        # linear
        logits = pooled @ lin_w + lin_b  # (B, C)
        return logits, hidden, pooled, windows

    def loss_and_grad(batch_idx, batch_y):
        B = batch_idx.shape[0]
        logits, hidden, pooled, windows = forward(batch_idx)
        # softmax cross-entropy
        logits -= logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        # gradient of loss w.r.t logits
        dlogits = probs.copy()
        dlogits[np.arange(B), batch_y] -= 1.0
        dlogits /= B
        # linear layer gradients
        dlin_w = pooled.T @ dlogits + L2 * lin_w
        dlin_b = dlogits.sum(axis=0)
        # backprop to pooled
        dpooled = dlogits @ lin_w.T  # (B, F)
        # backprop through global average pooling
        dhidden = dpooled[:, None, :] / d  # (B, 1, F) -> broadcast to (B, d, F)
        # backprop through ReLU
        dhidden[hidden <= 0] = 0.0
        # backprop through convolution
        dconv_w = np.einsum('bdke,bdf->fke', windows, dhidden) + L2 * conv_w
        dconv_b = dhidden.sum(axis=(0,1))
        # backprop to windows
        dwindows = np.einsum('bdf,fke->bdke', dhidden, conv_w)  # (B, d, K, E)
        # backprop to x_emb (via im2col)
        # dwindows corresponds to padded input gradients; we need to accumulate to x_emb
        # Since we used sliding_window_view with padding, we can use a similar view to add gradients.
        B = batch_idx.shape[0]
        padded_grad = np.zeros((B, d+2, E), dtype=np.float32)
        # dwindows has shape (B, d, K, E); we add to padded_grad at positions j:j+K
        # We'll use a loop over kernel positions for simplicity (K=3 small)
        for k in range(K):
            padded_grad[:, k:k+d, :] += dwindows[:, :, k, :]
        # remove padding
        dx_emb = padded_grad[:, 1:-1, :]  # (B, d, E)
        # backprop to byte_emb and pos_emb
        dbyte_emb = np.zeros_like(byte_emb)
        # accumulate gradients for each byte value
        np.add.at(dbyte_emb, batch_idx.ravel(), dx_emb.reshape(-1, E))
        dpos_emb = dx_emb.sum(axis=0)
        return [dbyte_emb, dpos_emb, dconv_w, dconv_b, dlin_w, dlin_b]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            batch_x, batch_y = X[idx], y[idx]
            grads = loss_and_grad(batch_x, batch_y)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    out = struct.pack("<6i", MAGIC, d, E, F, K, C)
    out += byte_emb.astype("<f4").tobytes()
    out += pos_emb.astype("<f4").tobytes()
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
 * Each input record is 64 bytes; output is one byte (class index 0 or 1). */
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
        fprintf(stderr, "unexpected dimensions\n"); return 3;
    }
    size_t expected = 24
        + 256L * E * 4
        + 64L * E * 4
        + (long)F * K * E * 4
        + F * 4
        + (long)F * C * 4
        + C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *byte_emb = (const float *)(hd + 6);
    const float *pos_emb = byte_emb + 256 * E;
    const float *conv_w = pos_emb + 64 * E;
    const float *conv_b = conv_w + (long)F * K * E;
    const float *lin_w = conv_b + F;
    const float *lin_b = lin_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Temporary buffers
    float emb_seq[64][8];       // (d, E)
    float conv_out[64][16];     // (d, F)
    float hidden[64][16];       // after ReLU
    float pooled[16];           // (F)
    float logits[2];            // (C)

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup + positional embedding
        for (int j = 0; j < d; j++) {
            const float *be = byte_emb + xi[j] * E;
            const float *pe = pos_emb + j * E;
            for (int e = 0; e < E; e++) emb_seq[j][e] = be[e] + pe[e];
        }

        // Convolution with kernel size 3, padding 1
        for (int j = 0; j < d; j++) {
            for (int f = 0; f < F; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - 1; // -1, 0, 1
                    if (idx >= 0 && idx < d) {
                        const float *w = conv_w + ((f * K + kk) * E);
                        for (int e = 0; e < E; e++) sum += emb_seq[idx][e] * w[e];
                    }
                }
                conv_out[j][f] = sum;
            }
        }

        // ReLU and accumulate for global average pooling
        for (int f = 0; f < F; f++) pooled[f] = 0.0f;
        for (int j = 0; j < d; j++) {
            for (int f = 0; f < F; f++) {
                float val = conv_out[j][f];
                hidden[j][f] = val > 0.0f ? val : 0.0f;
                pooled[f] += hidden[j][f];
            }
        }
        for (int f = 0; f < F; f++) pooled[f] /= d;

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * lin_w[f * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```