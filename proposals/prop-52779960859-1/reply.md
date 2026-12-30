```hypothesis
Family: label-conv1d — a tiny 1D CNN with shared byte embeddings, a few filters, and global average pooling.
Why: Anomalies (spikes, level shifts, frequency changes) are local temporal patterns; convolution captures them with translation invariance, unlike per-position linear models. The model is small (≈5 KiB) and inference is a few hundred FLOPs/item.
Failure signal: Dev accuracy does not exceed label-linear by ≥0.5% or inference cost exceeds 2× label-linear.
```

```python
"""label-conv1d: 1D CNN with byte embeddings for fixed-size byte-label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy only.
Architecture: embed[256,D] -> conv1d(F filters, kernel K, ReLU) -> global avg pool -> linear(C).
Exported as float32 little-endian: magic 0x434F4E56, d, D, F, K, C; then embed, conv_w, conv_b, fc_w, fc_b."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split, then fixed)
D = 4          # embedding dimension
F = 8          # number of filters
K = 3          # kernel size
LR = 3e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 30
SEED = 1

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
    assert d == 64 and C == 2
    rng = np.random.default_rng(SEED)

    # Parameters
    embed = (rng.normal(0, 1, (256, D)) * math.sqrt(2.0 / 256)).astype(np.float32)
    conv_w = (rng.normal(0, 1, (F, D, K)) * math.sqrt(2.0 / (D * K))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    fc_w = (rng.normal(0, 1, (F, C)) * math.sqrt(2.0 / F)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)
    params = [embed, conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # Forward
            # Embedding lookup: (bsz, d, D)
            emb = embed[xb]  # (bsz, d, D)
            # Conv1d: positions 0..d-K
            P = d - K + 1
            conv_out = np.zeros((bsz, P, F), np.float32)
            for p in range(P):
                window = emb[:, p:p+K, :]  # (bsz, K, D)
                # einsum: bkd, fdk -> bf
                conv_out[:, p, :] = np.einsum('bkd,fdk->bf', window, conv_w) + conv_b
            # ReLU
            np.maximum(conv_out, 0, out=conv_out)
            # Global average pool
            pooled = conv_out.mean(axis=1)  # (bsz, F)
            # Linear
            logits = pooled @ fc_w + fc_b  # (bsz, C)
            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits, dtype=np.float32)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yb] -= 1.0
            probs /= bsz  # dL/dlogits

            # Backward
            # fc_w, fc_b
            grad_fc_w = pooled.T @ probs + L2 * fc_w
            grad_fc_b = probs.sum(axis=0)
            # Pooled gradient
            grad_pooled = probs @ fc_w.T  # (bsz, F)
            # Conv_out gradient (before pool)
            grad_conv_out = grad_pooled[:, None, :] / P  # (bsz, 1, F) -> broadcast to (bsz, P, F)
            # ReLU mask
            grad_conv_out *= (conv_out > 0)
            # Conv weights and bias
            grad_conv_b = grad_conv_out.sum(axis=(0,1))
            grad_conv_w = np.zeros_like(conv_w)
            for p in range(P):
                window = emb[:, p:p+K, :]  # (bsz, K, D)
                grad_conv_w += np.einsum('bkd,bf->fdk', window, grad_conv_out[:, p, :])
            grad_conv_w += L2 * conv_w
            # Embedding gradient
            grad_emb = np.zeros_like(emb)
            for p in range(P):
                # grad_emb[:, p:p+K, :] += grad_conv_out[:, p, :] @ conv_w.transpose(0,2,1)  # (bsz, F) @ (F, K, D) -> (bsz, K, D)
                # Actually: for each filter f, kernel k, channel d: sum over b of grad_conv_out[b,p,f] * conv_w[f,d,k]
                # Equivalent to einsum: bf, fdk -> bkd
                grad_emb[:, p:p+K, :] += np.einsum('bf,fdk->bkd', grad_conv_out[:, p, :], conv_w)
            # Embedding lookup gradient: scatter-add
            grad_embed = np.zeros_like(embed)
            np.add.at(grad_embed, xb, grad_emb)
            grad_embed += L2 * embed

            grads = [grad_embed, grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    magic = 0x434F4E56  # 'CONV'
    header = struct.pack("<6i", magic, d, D, F, K, C)
    blob = (embed.tobytes() + conv_w.tobytes() + conv_b.tobytes() +
            fc_w.tobytes() + fc_b.tobytes())
    open(sys.argv[4], "wb").write(header + blob)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: one byte class (0/1).
 * Weights format: magic 0x434F4E56, int32 d,D,F,K,C; float32 embed[256*D], conv_w[F*D*K], conv_b[F], fc_w[F*C], fc_b[C]. */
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
    if (nw < 24 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], F = hd[3], K = hd[4], C = hd[5];
    if (d != 64 || C != 2 || D <= 0 || F <= 0 || K <= 0 || K > d) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 24L + 4L * (256L * D + (long)F * D * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *embed = (const float *)(hd + 6);
    const float *conv_w = embed + 256L * D;
    const float *conv_b = conv_w + (long)F * D * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *pooled = malloc(sizeof(float) * F);
    float *scores = malloc(sizeof(float) * C);
    int P = d - K + 1;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup on the fly while convolving
        // We'll keep a sliding window of K embeddings (each D floats)
        float window_emb[K][4]; // D <= 4 in practice, but allocate max D? Use D from header.
        // Actually D is known at compile? No, dynamic. Use variable-length arrays or malloc.
        // Since D is small (<=8), we can use stack arrays with max D=8.
        // But to be safe, allocate.
        float (*emb_window)[8] = malloc(sizeof(float) * K * D); // D max 8
        float *pool_sum = pooled; // reuse pooled array for sum
        for (int f = 0; f < F; f++) pool_sum[f] = 0.0f;

        // Process first K-1 positions to fill window
        for (int p = 0; p < K - 1; p++) {
            const float *e = embed + (long)xi[p] * D;
            for (int d_ = 0; d_ < D; d_++) emb_window[p][d_] = e[d_];
        }

        for (int p = K - 1; p < d; p++) {
            // Add new embedding at position p
            const float *e = embed + (long)xi[p] * D;
            for (int d_ = 0; d_ < D; d_++) emb_window[(p) % K][d_] = e[d_];

            // Compute conv for each filter at this position (window centered at p-K+1 .. p)
            // Window indices in emb_window: (p-K+1)%K ... p%K
            for (int f = 0; f < F; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int win_idx = (p - K + 1 + kk) % K;
                    const float *w = conv_w + ((long)f * D + 0) * K + kk; // stride: f*D*K + d_*K + kk
                    for (int d_ = 0; d_ < D; d_++) {
                        sum += emb_window[win_idx][d_] * w[d_ * K];
                    }
                }
                if (sum > 0.0f) pool_sum[f] += sum;
            }
        }

        // Global average pool
        for (int f = 0; f < F; f++) pooled[f] = pool_sum[f] / P;

        // Linear layer
        for (int c = 0; c < C; c++) {
            float s = fc_b[c];
            for (int f = 0; f < F; f++) s += pooled[f] * fc_w[(long)f * C + c];
            scores[c] = s;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
        free(emb_window);
    }
    return 0;
}
```