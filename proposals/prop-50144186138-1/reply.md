```hypothesis
Family: label-cnn1d (1D convolution on per-position embeddings).
Why: Anomalies (spikes, level shifts, frequency changes) are local temporal patterns in 64-sample sinusoids.
A small 1D conv (kernel=3, 8 channels) over learned per-position byte embeddings captures these efficiently.
Global max-pool + linear head gives a 2-class decision. Expected to beat linear on accuracy with ~2× inference cost.
Failure signal: dev accuracy ≤ label-linear (≈baseline) or >2× linear's instructions/item.
```
```python
"""label-cnn1d: 1D CNN on per-position byte embeddings for fixed-size ordinal sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: Embedding(64,256,C) -> Conv1d(kernel=3,pad=1,C->C) -> ReLU -> GlobalMaxPool -> Linear(C,2).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)). Seed=1 deterministic.
Export: magic=0x434E4E31, d=64, C, K=3, ncls=2; float32 embed[d][256][C], conv_w[K][C][C], conv_b[C], fc_w[C][2], fc_b[2]."""
import json, math, struct, sys
import numpy as np

C, K = 8, 3
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d, ncls = X.shape[1], card["classes"]
    assert d == 64 and ncls == 2 and all(t == "ordinal" for t in card["input"]["types"])
    rng = np.random.default_rng(SEED)

    # Embedding: 64 positions x 256 values -> C
    embed = (rng.uniform(-1, 1, (d, 256, C)) * math.sqrt(6.0 / 256)).astype(np.float32)
    # Conv: K x C x C
    conv_w = (rng.uniform(-1, 1, (K, C, C)) * math.sqrt(6.0 / (K * C))).astype(np.float32)
    conv_b = np.zeros(C, np.float32)
    # FC: C -> 2
    fc_w = (rng.uniform(-1, 1, (C, ncls)) * math.sqrt(6.0 / C)).astype(np.float32)
    fc_b = np.zeros(ncls, np.float32)

    params = [embed, conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # Forward
            # Embedding lookup: [B, d, C]
            h = embed[xb]  # (B, 64, C)
            # Conv1d with padding=1
            hp = np.pad(h, ((0,0),(1,1),(0,0)), mode='constant')  # (B, 66, C)
            conv_out = np.zeros((bsz, d, C), np.float32)
            for k in range(K):
                conv_out += hp[:, k:k+d] @ conv_w[k]  # (B, d, C)
            conv_out += conv_b
            h = np.maximum(conv_out, 0)  # ReLU
            # Global max pool over time
            h = h.max(axis=1)  # (B, C)
            # FC
            logits = h @ fc_w + fc_b  # (B, 2)

            # Softmax + cross-entropy gradient
            logits = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yb] -= 1.0
            grad_logits = (probs / bsz).astype(np.float32)  # (B, 2)

            # Backward
            grad_fc_w = h.T @ grad_logits + L2 * fc_w  # (C, 2)
            grad_fc_b = grad_logits.sum(axis=0)        # (2,)
            grad_h = grad_logits @ fc_w.T              # (B, C)

            # Max pool backward: route gradient to max positions
            # We need the argmax positions from forward pass
            hp_pool = np.pad(h, ((0,0),(1,1),(0,0)), mode='constant')  # Wrong: h is post-pool
            # Recompute max positions
            h_pre_pool = np.maximum(conv_out, 0)  # (B, d, C)
            max_pos = h_pre_pool.argmax(axis=1)   # (B, C)
            grad_pre_pool = np.zeros_like(h_pre_pool)
            for i in range(bsz):
                for c in range(C):
                    grad_pre_pool[i, max_pos[i, c], c] = grad_h[i, c]

            # ReLU backward
            grad_conv = grad_pre_pool * (conv_out > 0)

            # Conv backward
            grad_conv_b = grad_conv.sum(axis=(0,1))  # (C,)
            grad_conv_w = np.zeros_like(conv_w)
            for k in range(K):
                grad_conv_w[k] = hp[:, k:k+d].transpose(0,2,1) @ grad_conv  # (C, C) but need sum over batch
                # Actually: (B, C, d) @ (B, d, C) -> (B, C, C) sum over B
                # hp[:, k:k+d] is (B, d, C), grad_conv is (B, d, C)
                # We want sum_b hp[b,:,c_in] * grad_conv[b,:,c_out]
            # Let's do it properly
            grad_conv_w = np.zeros((K, C, C), np.float32)
            for k in range(K):
                x_k = hp[:, k:k+d]  # (B, d, C)
                # x_k^T @ grad_conv summed over batch
                for b in range(bsz):
                    grad_conv_w[k] += x_k[b].T @ grad_conv[b]
            grad_conv_w += L2 * conv_w

            # Embedding backward: scatter-add
            grad_embed = np.zeros_like(embed)
            for b in range(bsz):
                for pos in range(d):
                    val = xb[b, pos]
                    grad_embed[pos, val] += grad_conv[b, pos]
            grad_embed += L2 * embed

            grads = [grad_embed, grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * g * g
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # magic, d, C, K, ncls
    out = struct.pack("<5i", 0x434E4E31, d, C, K, ncls)
    out += embed.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0/1).
 * Weights: magic=0x434E4E31, d=64, C, K=3, ncls=2;
 * float32 embed[d][256][C], conv_w[K][C][C], conv_b[C], fc_w[C][2], fc_b[2]. */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], K = hd[3], ncls = hd[4];
    if (d != 64 || K != 3 || ncls != 2 || C <= 0 || C > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 20 +
        (size_t)d * 256 * C * 4 +
        (size_t)K * C * C * 4 +
        (size_t)C * 4 +
        (size_t)C * ncls * 4 +
        (size_t)ncls * 4;
    if ((size_t)nw != expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *embed = (const float *)(hd + 5);
    const float *conv_w = embed + (size_t)d * 256 * C;
    const float *conv_b = conv_w + (size_t)K * C * C;
    const float *fc_w = conv_b + C;
    const float *fc_b = fc_w + (size_t)C * ncls;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * d * C);        // embedded sequence
    float *hp = malloc(sizeof(float) * (d + 2) * C); // padded
    float *conv_out = malloc(sizeof(float) * d * C);
    float *pooled = malloc(sizeof(float) * C);
    float *logits = malloc(sizeof(float) * ncls);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int p = 0; p < d; p++) {
            const float *e = embed + ((size_t)p * 256 + xi[p]) * C;
            memcpy(h + p * C, e, C * sizeof(float));
        }

        // Pad (constant zero)
        memset(hp, 0, (d + 2) * C * sizeof(float));
        memcpy(hp + C, h, d * C * sizeof(float)); // offset by 1 position

        // Conv1d K=3, pad=1 -> output length d
        for (int p = 0; p < d; p++) {
            for (int c_out = 0; c_out < C; c_out++) {
                float acc = conv_b[c_out];
                for (int k = 0; k < K; k++) {
                    const float *w = conv_w + ((size_t)k * C + c_out) * C;
                    const float *inp = hp + (p + k) * C;
                    for (int c_in = 0; c_in < C; c_in++) {
                        acc += inp[c_in] * w[c_in];
                    }
                }
                conv_out[p * C + c_out] = acc;
            }
        }

        // ReLU + global max pool
        for (int c = 0; c < C; c++) {
            float m = -INFINITY;
            for (int p = 0; p < d; p++) {
                float v = conv_out[p * C + c];
                if (v > m) m = v;
            }
            pooled[c] = m > 0.0f ? m : 0.0f;
        }

        // FC
        for (int c = 0; c < ncls; c++) {
            float acc = fc_b[c];
            for (int u = 0; u < C; u++) {
                acc += pooled[u] * fc_w[u * ncls + c];
            }
            logits[c] = acc;
        }

        // Argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```