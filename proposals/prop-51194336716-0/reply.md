```hypothesis
A 1D convolutional network on learned per-position embeddings captures local temporal patterns (spikes, level shifts, frequency changes) better than independent byte features. The model uses 8-d embeddings per byte position, a kernel-3 convolution with 16 filters, global average pooling, and a linear head. If dev accuracy does not exceed label-linear by at least 1%, the added complexity is not justified.
```
```python
"""label-conv1d: 1D CNN on per-position embeddings for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: embed[64][256][E] -> conv1d(kernel=3, F filters, ReLU) -> global avg pool -> linear(C).
Exported weights: magic 0x434E5631, d, E, F, K, C; float32 embed[d][256][E], conv_w[F][K][E], conv_b[F], lin_w[F][C], lin_b[C].
Deterministic (seed 1), single thread, Adam lr=1e-3, L2=1e-4, batch=64, epochs=20."""
import json, math, struct, sys

import numpy as np

E = 8          # embedding dimension
F = 16         # number of conv filters
K = 3          # kernel size (odd)
PAD = K // 2   # same padding
SEED, LR, L2, BATCH, EPOCHS = 1, 1e-3, 1e-4, 64, 20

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
    # He init for embeddings (fan-in 1), conv (fan-in K*E), linear (fan-in F)
    embed = (rng.normal(0, math.sqrt(2.0), (d, 256, E)) * 0.01).astype(np.float32)
    conv_w = (rng.normal(0, math.sqrt(2.0 / (K * E)), (F, K, E))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    lin_w  = (rng.normal(0, math.sqrt(2.0 / F), (F, C))).astype(np.float32)
    lin_b  = np.zeros(C, np.float32)

    params = [embed, conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(xb):
        # xb: (B, d) uint8
        B = xb.shape[0]
        # embedding lookup
        emb = embed[np.arange(d), xb.T].transpose(1, 0, 2)  # (B, d, E)
        # conv1d same padding
        emb_pad = np.pad(emb, ((0,0),(PAD,PAD),(0,0)), mode='constant')
        conv_out = np.zeros((B, d, F), np.float32)
        for f in range(F):
            for k in range(K):
                conv_out[:, :, f] += emb_pad[:, k:k+d, :] @ conv_w[f, k, :]
        conv_out += conv_b
        np.maximum(conv_out, 0, out=conv_out)  # ReLU
        # global average pooling
        pool = conv_out.mean(axis=1)  # (B, F)
        # linear
        logits = pool @ lin_w + lin_b  # (B, C)
        return emb, conv_out, pool, logits

    def loss_grad(logits, yb):
        B = logits.shape[0]
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), yb] -= 1.0
        return probs / B  # (B, C)

    n = X.shape[0]
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            emb, conv_out, pool, logits = forward(xb)
            grad_logits = loss_grad(logits, yb)  # (B, C)

            # linear grads
            grad_lin_w = pool.T @ grad_logits + L2 * lin_w
            grad_lin_b = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ lin_w.T  # (B, F)

            # pool grad (avg pool)
            grad_conv_out = grad_pool[:, None, :] / d  # (B, 1, F) -> broadcast to (B, d, F)

            # ReLU grad
            grad_conv_out[conv_out <= 0] = 0

            # conv grads
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = grad_conv_out.sum(axis=(0,1))
            emb_pad = np.pad(emb, ((0,0),(PAD,PAD),(0,0)), mode='constant')
            for f in range(F):
                for k in range(K):
                    grad_conv_w[f, k, :] = emb_pad[:, k:k+d, :].transpose(0,2,1) @ grad_conv_out[:, :, f]
                    grad_conv_w[f, k, :] += L2 * conv_w[f, k, :]

            # embedding grads
            grad_emb = np.zeros_like(emb)
            for f in range(F):
                for k in range(K):
                    grad_emb += grad_conv_out[:, :, f][:, :, None] * conv_w[f, k, :][None, None, :]
            # scatter back to embed (d, 256, E)
            grad_embed = np.zeros_like(embed)
            np.add.at(grad_embed, (np.arange(d)[:,None], xb.T), grad_emb.transpose(1,0,2))

            grads = [grad_embed, grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    magic = 0x434E5631  # 'CNV1'
    hdr = struct.pack("<6i", magic, d, E, F, K, C)
    out = hdr
    out += embed.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += lin_w.astype("<f4").tobytes()
    out += lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input: d bytes per record (d=64). Output: one byte class (0 or 1).
 * Weights format: magic 0x434E5631, d, E, F, K, C (int32 each).
 * Then float32 arrays in order: embed[d][256][E], conv_w[F][K][E], conv_b[F], lin_w[F][C], lin_b[C].
 * Conv1d with same padding (pad=K/2), ReLU, global average pooling, linear.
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
    if (nw < 24 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], K = hd[4], C = hd[5];
    int PAD = K / 2;
    if (C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad weights dims\n"); return 3; }

    size_t expected = 24
        + (size_t)d * 256 * E * 4
        + (size_t)F * K * E * 4
        + (size_t)F * 4
        + (size_t)F * C * 4
        + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 6);
    const float *embed = p; p += (size_t)d * 256 * E;
    const float *conv_w = p; p += (size_t)F * K * E;
    const float *conv_b = p; p += F;
    const float *lin_w = p; p += (size_t)F * C;
    const float *lin_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_seq = malloc((size_t)d * E * sizeof(float));
    float *conv_out = malloc((size_t)d * F * sizeof(float));
    float *pool = malloc((size_t)F * sizeof(float));
    float *logits = malloc((size_t)C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // embedding lookup
        for (int j = 0; j < d; j++) {
            const float *e = embed + ((size_t)j * 256 + xi[j]) * E;
            memcpy(emb_seq + (size_t)j * E, e, E * sizeof(float));
        }

        // conv1d same padding
        for (int t = 0; t < d; t++) {
            for (int f = 0; f < F; f++) {
                float acc = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int src = t + kk - PAD;
                    if (src >= 0 && src < d) {
                        const float *w = conv_w + ((size_t)f * K + kk) * E;
                        const float *in = emb_seq + (size_t)src * E;
                        for (int e = 0; e < E; e++) acc += in[e] * w[e];
                    }
                }
                conv_out[(size_t)t * F + f] = acc > 0 ? acc : 0;
            }
        }

        // global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int t = 0; t < d; t++) sum += conv_out[(size_t)t * F + f];
            pool[f] = sum / d;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float acc = lin_b[c];
            for (int f = 0; f < F; f++) acc += pool[f] * lin_w[(size_t)f * C + c];
            logits[c] = acc;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(emb_seq); free(conv_out); free(pool); free(logits);
    return 0;
}
```