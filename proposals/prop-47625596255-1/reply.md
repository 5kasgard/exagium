```hypothesis
Family: label-cnn — a 1D convolutional network with shared byte embeddings, a single convolutional layer (kernel=3, 64 filters), global average pooling, and a linear output. It captures local n-gram statistics with parameter sharing and non-linearity, generalizing better than fixed n-gram back-off. The 16-byte context is small enough for a shallow CNN to model all relevant patterns. If dev accuracy does not exceed 0.5157, it shows that pure local convolution without recurrence or attention cannot capture the long-range dependencies that Kneser-Ney handles via high-order n-grams.
```

```python
"""label-cnn: 1D CNN with shared embeddings for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: embedding(256,32) -> conv1d(32,64,k=3,pad=1) -> ReLU -> global avg pool -> linear(64,65).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights format: magic 0x434E4E31, d,E,K,ks,C; float32 embedding[256,E], conv_w[K,E*ks], conv_b[K], lin_w[C,K], lin_b[C]."""
import json, math, struct, sys

import numpy as np

E = 32          # embedding dimension
K = 64          # number of filters
KS = 3          # kernel size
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

def softmax_cross_entropy_grad(logits, targets):
    """logits: (B,C), targets: (B,) int. Returns (B,C) gradient of loss w.r.t logits."""
    B = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(B), targets] -= 1.0
    return probs / B

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]          # 16
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # parameters
    emb = (rng.normal(0, 0.01, (256, E))).astype(np.float32)
    conv_w = (rng.normal(0, math.sqrt(2.0 / (E * KS)), (K, E * KS))).astype(np.float32)
    conv_b = np.zeros(K, np.float32)
    lin_w = (rng.normal(0, math.sqrt(2.0 / K), (C, K))).astype(np.float32)
    lin_b = np.zeros(C, np.float32)
    params = [emb, conv_w, conv_b, lin_w, lin_b]

    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B,16)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # --- forward ---
            # embedding lookup
            emb_x = emb[xb]                      # (B,16,E)
            # im2col with padding=1
            pad_emb = np.pad(emb_x, ((0,0),(1,1),(0,0)), mode='constant')  # (B,18,E)
            cols = np.lib.stride_tricks.sliding_window_view(pad_emb, (KS, E), axis=(1,2))  # (B,16,1,3,E)
            cols = cols.reshape(B, 16, E * KS)   # (B,16,3E)
            conv_pre = cols @ conv_w.T + conv_b  # (B,16,K)
            conv_out = np.maximum(conv_pre, 0)   # ReLU
            pool = conv_out.mean(axis=1)         # (B,K)
            logits = pool @ lin_w.T + lin_b      # (B,C)

            # --- loss & backward ---
            grad_logits = softmax_cross_entropy_grad(logits, yb)  # (B,C)

            # linear
            grad_lin_w = grad_logits.T @ pool + L2 * lin_w
            grad_lin_b = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ lin_w  # (B,K)

            # pool (average)
            grad_conv_out = grad_pool[:, None, :] / 16  # (B,1,K) -> broadcast to (B,16,K)

            # ReLU
            grad_conv_out = grad_conv_out * (conv_pre > 0).astype(np.float32)  # (B,16,K)

            # conv
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for b in range(B):
                grad_conv_w += grad_conv_out[b].T @ cols[b]  # (K, 3E)
            grad_conv_b = grad_conv_out.sum(axis=(0,1))

            # im2col -> embedding gradient
            grad_cols = grad_conv_out @ conv_w  # (B,16,3E)
            grad_cols = grad_cols.reshape(B, 16, KS, E)
            grad_emb = np.zeros_like(emb)
            # accumulate gradients into embedding indices
            # we need to scatter-add grad_cols into grad_emb[xb]
            # Since xb is (B,16), we can use np.add.at
            # For each position in the window:
            #   window positions: i-1, i, i (relative to padded)
            for offset in range(KS):
                pos = offset  # in padded coordinates, the window starts at pos
                # the indices in original sequence: pos-1 (since pad left=1)
                orig_pos = pos - 1
                if 0 <= orig_pos < d:
                    idxs = xb[:, orig_pos]  # (B,)
                    # add grad_cols[:, pos, offset, :] to grad_emb[idxs]
                    np.add.at(grad_emb, idxs, grad_cols[:, pos, offset, :])

            # L2 on embedding (optional, but consistent)
            # we don't apply L2 to embedding in this simple version

            grads = [grad_emb, grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5i", magic, d, E, K, KS, C)
    # note: we pack 5 ints but struct format has 5i? Actually we have 6 values: magic,d,E,K,KS,C -> 6 ints.
    # Let's fix: magic, d, E, K, KS, C
    header = struct.pack("<6i", magic, d, E, K, KS, C)
    body = (emb.astype("<f4").tobytes() +
            conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            lin_w.astype("<f4").tobytes() +
            lin_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index 0..64).
 * Weights format: magic 0x434E4E31, d,E,K,KS,C; float32 embedding[256*E], conv_w[K*E*KS], conv_b[K], lin_w[C*K], lin_b[C]. */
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
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], K = hd[3], KS = hd[4], C = hd[5];
    if (d != 16 || KS != 3 || C != 65) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 24 + 4L * (256L * E + (long)K * E * KS + K + (long)C * K + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *conv_w = emb + 256L * E;
    const float *conv_b = conv_w + (long)K * E * KS;
    const float *lin_w = conv_b + K;
    const float *lin_b = lin_w + (long)C * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *emb_x = malloc(sizeof(float) * d * E);
    float *conv_pre = malloc(sizeof(float) * d * K);
    float *pool = malloc(sizeof(float) * K);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // embedding lookup
        for (int p = 0; p < d; p++) {
            const float *e = emb + (long)xi[p] * E;
            memcpy(emb_x + (long)p * E, e, E * sizeof(float));
        }

        // conv1d with padding=1
        for (int p = 0; p < d; p++) {
            for (int f = 0; f < K; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < KS; kk++) {
                    int q = p + kk - 1; // KS=3, padding=1
                    if (q >= 0 && q < d) {
                        const float *w = conv_w + ((long)f * E * KS + kk * E);
                        const float *in = emb_x + (long)q * E;
                        for (int c = 0; c < E; c++) sum += in[c] * w[c];
                    }
                }
                conv_pre[(long)p * K + f] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // global average pooling
        for (int f = 0; f < K; f++) {
            float sum = 0;
            for (int p = 0; p < d; p++) sum += conv_pre[(long)p * K + f];
            pool[f] = sum / d;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < K; f++) sum += pool[f] * lin_w[(long)c * K + f];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(emb_x); free(conv_pre); free(pool); free(logits);
    return 0;
}
```