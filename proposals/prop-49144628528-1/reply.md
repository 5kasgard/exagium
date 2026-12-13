```hypothesis
We propose a "label-rnn" family: a small recurrent neural network with shared embeddings across the 16‑byte context. An RNN can model sequential dependencies better than n‑gram or MLP baselines, and its parameter count stays tiny (≈12k). If dev accuracy does not exceed 0.5157 (the Kneser‑Ney baseline), the model capacity or training regimen is insufficient for this dataset size.
```

```python
"""label-rnn: a tiny recurrent network for next-character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only.
Exports weights as: int32 magic 0x524E4E31, E, H, C; float32 embed[65*E], W_xh[E*H], W_hh[H*H], b_h[H], W_hy[H*C], b_y[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
E = 32          # embedding size
H = 64          # hidden size
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 64
EPOCHS = 30
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    class_chars = card["class_chars"]
    # Build byte -> class index mapping (0..64)
    byte_to_class = np.full(256, -1, dtype=np.int32)
    for idx, ch in enumerate(class_chars):
        byte_to_class[ord(ch)] = idx

    # Load training data
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 16)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)  # already class indices
    N = X_raw.shape[0]
    # Map input bytes to class indices
    X = byte_to_class[X_raw]  # (N, 16) int32

    C = card["classes"]  # 65
    rng = np.random.default_rng(SEED)

    # Initialize parameters
    embed = (rng.uniform(-1, 1, (65, E)) * math.sqrt(6.0 / 65)).astype(np.float32)
    W_xh  = (rng.uniform(-1, 1, (E, H)) * math.sqrt(6.0 / E)).astype(np.float32)
    W_hh  = (rng.uniform(-1, 1, (H, H)) * math.sqrt(6.0 / H)).astype(np.float32)
    b_h   = np.zeros(H, np.float32)
    W_hy  = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b_y   = np.zeros(C, np.float32)

    params = [embed, W_xh, W_hh, b_h, W_hy, b_y]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]          # (B, 16)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward pass
            h = np.zeros((B, H), np.float32)
            hs = []              # store hidden states for BPTT
            embs = embed[xb]     # (B, 16, E)
            for step in range(16):
                h = np.tanh(embs[:, step] @ W_xh + h @ W_hh + b_h)
                hs.append(h.copy())
            logits = h @ W_hy + b_y  # (B, C)

            # Softmax cross-entropy loss and gradient
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            dlogits = (probs / B).astype(np.float32)   # (B, C)

            # Gradients for output layer
            dW_hy = hs[-1].T @ dlogits + L2 * W_hy
            db_y  = dlogits.sum(axis=0) + L2 * b_y
            dh = dlogits @ W_hy.T  # (B, H)

            # Backprop through time
            dW_xh = np.zeros_like(W_xh)
            dW_hh = np.zeros_like(W_hh)
            db_h  = np.zeros_like(b_h)
            dembed = np.zeros_like(embed)

            for step in reversed(range(16)):
                h_t = hs[step]
                dh_raw = dh * (1.0 - h_t * h_t)  # tanh derivative
                if step == 0:
                    h_prev = np.zeros((B, H), np.float32)
                else:
                    h_prev = hs[step-1]
                dW_xh += embs[:, step].T @ dh_raw + L2 * W_xh
                dW_hh += h_prev.T @ dh_raw + L2 * W_hh
                db_h  += dh_raw.sum(axis=0) + L2 * b_h
                dembed_step = dh_raw @ W_xh.T  # (B, E)
                # Accumulate embedding gradients
                np.add.at(dembed, xb[:, step], dembed_step)
                dh = dh_raw @ W_hh.T

            grads = [dembed, dW_xh, dW_hh, db_h, dW_hy, db_y]

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = BETA1 * m[i] + (1 - BETA1) * g
                v[i] = BETA2 * v[i] + (1 - BETA2) * (g * g)
                m_hat = m[i] / (1 - BETA1 ** t)
                v_hat = v[i] / (1 - BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    # Write weights.bin
    magic = 0x524E4E31  # 'RNN1'
    header = struct.pack("<4i", magic, E, H, C)
    # Flatten in order: embed, W_xh, W_hh, b_h, W_hy, b_y
    flat = np.concatenate([
        embed.ravel(),
        W_xh.ravel(),
        W_hh.ravel(),
        b_h.ravel(),
        W_hy.ravel(),
        b_y.ravel()
    ]).astype("<f4")
    with open(sys.argv[4], "wb") as f:
        f.write(header)
        f.write(flat.tobytes())

if __name__ == "__main__":
    main()
```

```c
/* label-rnn inference: ./infer weights.bin in.rec N
 * Input record: 16 raw bytes. Output record: 1 byte (class index 0..64). */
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
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;

    /* Load weights */
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x524E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int E = hd[1], H = hd[2], C = hd[3];
    if (C != 65) { fprintf(stderr, "unexpected class count %d\n", C); return 3; }
    long expected = 16 + 4L * (65L*E + (long)E*H + (long)H*H + H + (long)H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *embed = p; p += 65 * E;
    const float *W_xh = p; p += E * H;
    const float *W_hh = p; p += H * H;
    const float *b_h  = p; p += H;
    const float *W_hy = p; p += H * C;
    const float *b_y  = p;

    /* Build byte->class mapping from the fixed class_chars */
    static const unsigned char class_chars[65] = {
        10, 32, 33, 36, 38, 39, 44, 45, 46, 51, 58, 59, 63,
        65,66,67,68,69,70,71,72,73,74,75,76,77,78,79,80,81,82,83,84,85,86,87,88,89,90,
        97,98,99,100,101,102,103,104,105,106,107,108,109,110,111,112,113,114,115,116,117,118,119,120,121,122
    };
    int8_t byte_to_class[256];
    for (int i = 0; i < 256; i++) byte_to_class[i] = -1;
    for (int i = 0; i < 65; i++) byte_to_class[class_chars[i]] = i;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(H * sizeof(float));
    float *h_new = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < 16; step++) {
            int cls = byte_to_class[xi[step]];
            if (cls < 0) cls = 0;               // fallback (should not happen)
            const float *emb = embed + cls * E;

            /* h_new = tanh(emb @ W_xh + h @ W_hh + b_h) */
            for (int j = 0; j < H; j++) {
                float sum = b_h[j];
                for (int e = 0; e < E; e++) sum += emb[e] * W_xh[e * H + j];
                for (int u = 0; u < H; u++) sum += h[u] * W_hh[u * H + j];
                h_new[j] = tanhf(sum);
            }
            memcpy(h, h_new, H * sizeof(float));
        }

        /* logits = h @ W_hy + b_y */
        for (int c = 0; c < C; c++) {
            float sum = b_y[c];
            for (int u = 0; u < H; u++) sum += h[u] * W_hy[u * C + c];
            logits[c] = sum;
        }

        /* argmax */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(h); free(h_new); free(logits);
    return 0;
}
```