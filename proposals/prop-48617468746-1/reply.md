```hypothesis
Family: label-embmlp (shared character embeddings + positional embeddings + 2-layer MLP).
Why: The task is character-level language modeling with 16-byte context. Kneser-Ney (label-kn) excels at capturing local n-gram statistics but cannot generalize to unseen patterns. A neural model with shared embeddings learns distributed representations of characters, enabling generalization across positions and capturing longer-range interactions via the MLP. Unlike label-linear/label-mlp16 which use per-position one-hot encodings (no parameter sharing), label-embmlp shares embeddings across all 16 positions, drastically reducing parameters while modeling positional information via learned positional embeddings. This should beat label-kn's 0.5157 dev accuracy.
Failure signal: Dev accuracy ≤ 0.5157 (does not surpass Kneser-Ney).
```
```python
"""label-embmlp: shared embeddings + positional embeddings + 2-layer MLP for next-char prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Weights format (little-endian):
  int32 magic=0x454D424C, d=16, E, H, C=65
  float32 shared_emb[256*E], pos_emb[16*E]
  if H>0: float32 W1[d*E*H], b1[H], W2[H*C], b2[C]
  else:   float32 W1[d*E*C], b1[C]"""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
E = 32          # embedding dimension
H = 64          # hidden size (0 for linear)
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 50
SAMPLES = 600000  # max samples per epoch for epoch count

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]  # 16
    C = card["classes"]         # 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    shared_emb = (rng.normal(0, 1/math.sqrt(256), (256, E))).astype(np.float32)
    pos_emb    = (rng.normal(0, 1/math.sqrt(E), (d, E))).astype(np.float32)
    if H:
        W1 = (rng.normal(0, math.sqrt(2.0/(d*E)), (d*E, H))).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.normal(0, math.sqrt(2.0/H), (H, C))).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [shared_emb, pos_emb, W1, b1, W2, b2]
    else:
        W1 = (rng.normal(0, math.sqrt(2.0/(d*E)), (d*E, C))).astype(np.float32)
        b1 = np.zeros(C, np.float32)
        params = [shared_emb, pos_emb, W1, b1]

    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    # Training loop
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward
            emb = shared_emb[xb] + pos_emb                    # (B, d, E)
            flat = emb.reshape(B, d*E)                        # (B, d*E)
            if H:
                hidden = np.maximum(flat @ W1 + b1, 0)        # (B, H)
                logits = hidden @ W2 + b2                     # (B, C)
            else:
                logits = flat @ W1 + b1                       # (B, C)

            # Softmax cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            dlogits = (probs / B).astype(np.float32)          # (B, C)

            # Backward
            grads = [np.zeros_like(p) for p in params]
            if H:
                # W2, b2
                grads[4] = hidden.T @ dlogits + L2 * W2
                grads[5] = dlogits.sum(axis=0)
                # hidden
                dhidden = (dlogits @ W2.T) * (hidden > 0)     # (B, H)
                # W1, b1
                grads[2] = flat.T @ dhidden + L2 * W1
                grads[3] = dhidden.sum(axis=0)
                # flat
                dflat = dhidden @ W1.T                        # (B, d*E)
            else:
                grads[2] = flat.T @ dlogits + L2 * W1
                grads[3] = dlogits.sum(axis=0)
                dflat = dlogits @ W1.T                        # (B, d*E)

            # Embedding gradients
            demb = dflat.reshape(B, d, E)                     # (B, d, E)
            # shared_emb: accumulate over positions and batch
            np.add.at(grads[0], xb.ravel(), demb.reshape(-1, E))
            # pos_emb: sum over batch
            grads[1] += demb.sum(axis=0)

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9**t)
                v_hat = v / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    magic = 0x454D424C  # "L B M E"
    header = struct.pack("<5i", magic, d, E, H, C)
    out = header
    out += shared_emb.astype("<f4").tobytes()
    out += pos_emb.astype("<f4").tobytes()
    if H:
        out += params[2].astype("<f4").tobytes()  # W1
        out += params[3].astype("<f4").tobytes()  # b1
        out += params[4].astype("<f4").tobytes()  # W2
        out += params[5].astype("<f4").tobytes()  # b2
    else:
        out += params[2].astype("<f4").tobytes()  # W1
        out += params[3].astype("<f4").tobytes()  # b1
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-embmlp inference: ./infer weights.bin in.rec N
 * Each input record: 16 bytes. Output record: 1 byte (class index). */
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
    if (nw < 20 || hd[0] != 0x454D424C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H < 0) { fprintf(stderr, "bad header dims\n"); return 3; }

    size_t expected = 20
        + (size_t)256 * E * 4
        + (size_t)d   * E * 4
        + (H ? (size_t)d*E*H + H + (size_t)H*C + C : (size_t)d*E*C + C) * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: got %ld, expected %zu\n", nw, expected); return 3; }

    const float *shared_emb = (const float *)(hd + 5);
    const float *pos_emb    = shared_emb + 256 * E;
    const float *W1 = pos_emb + d * E;
    const float *b1 = W1 + (H ? (size_t)d*E*H : (size_t)d*E*C);
    const float *W2 = H ? b1 + H : NULL;
    const float *b2 = H ? W2 + (size_t)H*C : NULL;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb = malloc(sizeof(float) * d * E);
    float *flat = malloc(sizeof(float) * d * E);
    float *hidden = H ? malloc(sizeof(float) * H) : NULL;
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // embed + positional
        for (int j = 0; j < d; j++) {
            const float *se = shared_emb + xi[j] * E;
            const float *pe = pos_emb + j * E;
            float *out = emb + j * E;
            for (int e = 0; e < E; e++) out[e] = se[e] + pe[e];
        }
        // flatten (already contiguous)
        memcpy(flat, emb, sizeof(float) * d * E);

        if (H) {
            // hidden = ReLU(flat @ W1 + b1)
            for (int h = 0; h < H; h++) {
                float sum = b1[h];
                for (int k = 0; k < d*E; k++) sum += flat[k] * W1[(size_t)k * H + h];
                hidden[h] = sum > 0 ? sum : 0;
            }
            // logits = hidden @ W2 + b2
            for (int c = 0; c < C; c++) {
                float sum = b2[c];
                for (int h = 0; h < H; h++) sum += hidden[h] * W2[(size_t)h * C + c];
                logits[c] = sum;
            }
        } else {
            // logits = flat @ W1 + b1
            for (int c = 0; c < C; c++) {
                float sum = b1[c];
                for (int k = 0; k < d*E; k++) sum += flat[k] * W1[(size_t)k * C + c];
                logits[c] = sum;
            }
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(emb); free(flat); free(hidden); free(logits);
    return 0;
}
```