```hypothesis
We propose label-posemb: a positional embedding MLP that maps each of the 16 context bytes to a learned 8-d embedding, adds a learned positional embedding, and feeds the concatenated 128-d vector through a 64-unit ReLU layer to 65 logits. This captures position-sensitive character patterns more efficiently than flat one-hot linear models and generalizes better than n-grams by sharing embeddings across positions. If dev accuracy does not exceed 0.5157 (label-kn), the hypothesis fails.
```
```python
"""label-posemb: positional embedding + 1-hidden-layer MLP for next-char prediction.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Weights format (little-endian):
  int32 magic=0x44424D45 ('EMBD'), d=16, E=8, H=64, C=65, V=66
  uint8 byte_to_class[256]
  float32 char_emb[V*E], pos_emb[d*E], W1[(d*E)*H], b1[H], W2[H*C], b2[C]"""
import json, math, struct, sys

import numpy as np

E, H = 8, 64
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
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    class_chars = card["class_chars"]   # list of 65 single-char strings

    # mapping from byte value (0-255) to class index 0..64, 65=UNK
    byte_to_class = np.full(256, 65, dtype=np.uint8)
    for idx, ch in enumerate(class_chars):
        byte_to_class[ord(ch)] = idx
    V = 66

    # load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # convert bytes to class indices
    X = byte_to_class[X_bytes]   # (n, d) uint8, values 0..65

    rng = np.random.default_rng(SEED)
    # init embeddings and weights
    char_emb = (rng.uniform(-1, 1, (V, E)) * math.sqrt(6.0 / V)).astype(np.float32)
    pos_emb  = (rng.uniform(-1, 1, (d, E)) * math.sqrt(6.0 / d)).astype(np.float32)
    W1 = (rng.uniform(-1, 1, (d*E, H)) * math.sqrt(6.0 / (d*E))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [char_emb, pos_emb, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    # training loop
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)

            # embed: (B, d, E)
            ce = char_emb[xb]               # (B, d, E)
            pe = pos_emb[np.newaxis, :, :]  # (1, d, E)
            h0 = ce + pe                    # (B, d, E)
            h0_flat = h0.reshape(len(yb), d*E)   # (B, d*E)

            # hidden layer
            a1 = h0_flat @ W1 + b1          # (B, H)
            h1 = np.maximum(a1, 0)          # ReLU

            # output layer
            logits = h1 @ W2 + b2           # (B, C)

            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits, dtype=np.float32)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            grad_out = (probs / len(yb)).astype(np.float32)   # (B, C)

            # backprop
            grad_W2 = h1.T @ grad_out + L2 * W2
            grad_b2 = grad_out.sum(axis=0)
            grad_h1 = grad_out @ W2.T
            grad_h1[a1 <= 0] = 0.0
            grad_W1 = h0_flat.T @ grad_h1 + L2 * W1
            grad_b1 = grad_h1.sum(axis=0)

            # gradients for embeddings
            grad_h0_flat = grad_h1 @ W1.T                 # (B, d*E)
            grad_h0 = grad_h0_flat.reshape(len(yb), d, E) # (B, d, E)

            # char_emb gradients: scatter-add
            grad_char_emb = np.zeros_like(char_emb)
            np.add.at(grad_char_emb, xb.ravel(), grad_h0.reshape(-1, E))
            grad_char_emb += L2 * char_emb

            # pos_emb gradients: sum over batch
            grad_pos_emb = grad_h0.sum(axis=0) + L2 * pos_emb

            grads = [grad_char_emb, grad_pos_emb, grad_W1, grad_b1, grad_W2, grad_b2]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights.bin
    magic = 0x44424D45  # 'EMBD' little-endian
    header = struct.pack("<6i", magic, d, E, H, C, V)
    mapping_bytes = byte_to_class.tobytes()
    arrays = [
        char_emb.astype("<f4").tobytes(),
        pos_emb.astype("<f4").tobytes(),
        W1.astype("<f4").tobytes(),
        b1.astype("<f4").tobytes(),
        W2.astype("<f4").tobytes(),
        b2.astype("<f4").tobytes(),
    ]
    with open(sys.argv[4], "wb") as f:
        f.write(header)
        f.write(mapping_bytes)
        for arr in arrays:
            f.write(arr)

if __name__ == "__main__":
    main()
```
```c
/* label-posemb infer.c: ./infer weights.bin in.rec N
 * Input record: 16 raw bytes. Output record: 1 byte (class index 0..64).
 * Weights format (little-endian):
 *   int32 magic=0x44424D45, d=16, E=8, H=64, C=65, V=66
 *   uint8 byte_to_class[256]
 *   float32 char_emb[V*E], pos_emb[d*E], W1[(d*E)*H], b1[H], W2[H*C], b2[C] */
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
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 24 + 256) { fprintf(stderr, "weights too small\n"); return 3; }

    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x44424D45) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4], V = hd[5];
    if (d != 16 || E != 8 || H != 64 || C != 65 || V != 66) {
        fprintf(stderr, "unexpected dimensions\n"); return 3;
    }

    const unsigned char *byte_to_class = wb + 24;
    const float *p = (const float *)(wb + 24 + 256);
    const float *char_emb = p; p += (long)V * E;
    const float *pos_emb  = p; p += (long)d * E;
    const float *W1       = p; p += (long)d * E * H;
    const float *b1       = p; p += H;
    const float *W2       = p; p += (long)H * C;
    const float *b2       = p; p += C;

    long expected = 24 + 256 + 4L * ((long)V*E + (long)d*E + (long)d*E*H + H + (long)H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = malloc(sizeof(float) * (d*E + H + C));
    float *h0_flat = hidden;
    float *h1 = hidden + d*E;
    float *logits = hidden + d*E + H;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // embed: h0_flat = concat_j (char_emb[byte_to_class[xi[j]]] + pos_emb[j])
        for (int j = 0; j < d; j++) {
            uint8_t cls = byte_to_class[xi[j]];
            const float *ce = char_emb + (long)cls * E;
            const float *pe = pos_emb  + (long)j * E;
            float *out = h0_flat + j * E;
            for (int e = 0; e < E; e++) out[e] = ce[e] + pe[e];
        }

        // hidden layer: h1 = ReLU(h0_flat @ W1 + b1)
        for (int u = 0; u < H; u++) {
            float sum = b1[u];
            for (int v = 0; v < d*E; v++) sum += h0_flat[v] * W1[(long)v * H + u];
            h1[u] = sum > 0.0f ? sum : 0.0f;
        }

        // output layer: logits = h1 @ W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < H; u++) sum += h1[u] * W2[(long)u * C + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```