```hypothesis
Family: label-embed-mlp (position-wise character embeddings + one hidden ReLU layer).
Why: The 16-byte context has strong positional character patterns; per-position embeddings capture n-gram-like statistics with parameter sharing, while a hidden layer models interactions. This should surpass Kneser-Ney's fixed-order smoothing by learning distributed representations and non-linear combinations.
Failure signal: dev accuracy ≤ 0.5157 (label-kn's score) or inference cost > 2× label-linear.
```

```python
"""label-embed-mlp: position-wise embeddings + 1-hidden-layer MLP for next-char prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, numpy only."""
import json, math, struct, sys

import numpy as np

E = 32          # embedding size per position
H = 128         # hidden layer size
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
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    class_chars = card["class_chars"]   # list of 65 single-char strings

    # byte value -> class index (0..64)
    byte_to_class = np.zeros(256, dtype=np.uint8)
    for idx, ch in enumerate(class_chars):
        byte_to_class[ord(ch)] = idx

    # load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # convert context bytes to class indices
    X = byte_to_class[X_bytes]          # (n, d) uint8

    rng = np.random.default_rng(SEED)

    # parameters (all float32)
    # embeddings: d * C * E
    emb = (rng.uniform(-1, 1, (d, C, E)) * math.sqrt(6.0 / (C + E))).astype(np.float32)
    # MLP: W1 (d*E, H), b1 (H), W2 (H, C), b2 (C)
    fan_in = d * E
    W1 = (rng.uniform(-1, 1, (fan_in, H)) * math.sqrt(6.0 / fan_in)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]          # (b, d)
            yy = y[idx]         # (b,)

            # ----- forward -----
            # gather embeddings: (b, d, E)
            e = emb[np.arange(d)[None, :], x]        # (b, d, E)
            e_flat = e.reshape(len(idx), -1)         # (b, d*E)

            h_pre = e_flat @ W1 + b1                 # (b, H)
            h = np.maximum(h_pre, 0)                 # ReLU
            logits = h @ W2 + b2                     # (b, C)

            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits, dtype=np.float32)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            probs /= len(idx)                        # (b, C)

            # ----- backward -----
            # output layer
            gW2 = h.T @ probs                        # (H, C)
            gb2 = probs.sum(axis=0)                  # (C,)
            gh = probs @ W2.T                        # (b, H)

            # hidden layer (ReLU)
            gh_pre = gh * (h_pre > 0)                # (b, H)
            gW1 = e_flat.T @ gh_pre                  # (d*E, H)
            gb1 = gh_pre.sum(axis=0)                 # (H,)

            # embeddings
            ge_flat = gh_pre @ W1.T                  # (b, d*E)
            ge = ge_flat.reshape(len(idx), d, E)     # (b, d, E)
            gemb = np.zeros_like(emb)
            np.add.at(gemb, (np.arange(d)[None, :], x), ge)  # (d, C, E)

            # L2 regularization gradients
            gemb += L2 * emb
            gW1 += L2 * W1
            gW2 += L2 * W2

            grads = [gemb, gW1, gb1, gW2, gb2]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # ----- export weights.bin -----
    # magic 0x454D4245 ('EMBE'), d, E, H, C
    header = struct.pack("<5i", 0x454D4245, d, E, H, C)
    # embeddings: d * C * E floats (row-major: position, class, emb)
    emb_bytes = emb.astype("<f4").tobytes()
    # MLP weights
    W1_bytes = W1.astype("<f4").tobytes()
    b1_bytes = b1.astype("<f4").tobytes()
    W2_bytes = W2.astype("<f4").tobytes()
    b2_bytes = b2.astype("<f4").tobytes()

    with open(sys.argv[4], "wb") as f:
        f.write(header)
        f.write(emb_bytes)
        f.write(W1_bytes)
        f.write(b1_bytes)
        f.write(W2_bytes)
        f.write(b2_bytes)

if __name__ == "__main__":
    main()
```

```c
/* label-embed-mlp inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes (context). Output record: 1 byte (class index 0..64). */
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

/* byte value -> class index (0..64), 0 for unknown (should not occur). */
static const uint8_t byte_to_class[256] = {
    0,0,0,0,0,0,0,0,0,0, 1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
    2,0,3,4,5,6,7,0,8,9, 10,11,12,0,0,0,0,0,0,0,0,0,0,13,0,14,15,16,17,18,
    19,20,21,22,23,24,25,26,27,28, 29,30,31,32,33,34,35,36,37,38,39,40,41,42,
    0,0,0,0,0,0, 43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,64,
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0
};

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x454D4245) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0 ||
        nw != 20 + 4L * ((long)d * C * E + (long)d * E * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + (long)d * C * E;
    const float *b1 = W1 + (long)d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *e_flat = malloc(sizeof(float) * d * E);
    float *h = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* gather embeddings */
        for (int p = 0; p < d; p++) {
            int cls = byte_to_class[xi[p]];
            const float *src = emb + ((long)p * C + cls) * E;
            float *dst = e_flat + p * E;
            memcpy(dst, src, E * sizeof(float));
        }

        /* hidden layer: h = relu(e_flat @ W1 + b1) */
        for (int u = 0; u < H; u++) {
            float sum = b1[u];
            for (int v = 0; v < d * E; v++) sum += e_flat[v] * W1[(long)v * H + u];
            h[u] = sum > 0.0f ? sum : 0.0f;
        }

        /* output layer: logits = h @ W2 + b2 */
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < H; u++) sum += h[u] * W2[(long)u * C + c];
            logits[c] = sum;
        }

        /* argmax */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```