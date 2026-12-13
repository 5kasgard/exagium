```hypothesis
Family: label-nlm (positional embedding + 1-hidden-layer MLP).
Why: Fixed 16-byte context suits a shallow neural language model; positional embeddings capture local syntax, summed embedding is cheap, and a single ReLU layer adds non-linearity. Beats Kneser-Ney by learning distributed representations instead of relying on count statistics.
Failure signal: Dev accuracy ≤ 0.5157 or inference cost > label-kn (Ir/item > 4.9M).
```

```python
"""label-nlm: positional embeddings summed -> ReLU hidden -> softmax.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# hyper-parameters
E = 32          # embedding size
H = 128         # hidden size
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

MAGIC = 0x4E4C4D31  # 'NLM1'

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
    class_chars = card["class_chars"]   # list of 65 single-character strings

    # byte -> class index (0..64), unknown -> 0
    byte2cls = np.zeros(256, dtype=np.uint8)
    for idx, ch in enumerate(class_chars):
        byte2cls[ord(ch)] = idx

    # load training data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y_bytes = np.array([r[0] for r in records(sys.argv[3])], dtype=np.uint8)

    # map to class indices
    X = byte2cls[X_bytes]               # (N, 16) uint8
    y = byte2cls[y_bytes]               # (N,) uint8
    N = X.shape[0]

    rng = np.random.default_rng(SEED)

    # parameters
    embeddings = [rng.normal(0, 0.01, (65, E)).astype(np.float32) for _ in range(d)]
    W1 = (rng.uniform(-1, 1, (E, H)) * math.sqrt(6.0 / (E + H))).astype(np.float32)
    b1 = np.zeros(H, dtype=np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / (H + C))).astype(np.float32)
    b2 = np.zeros(C, dtype=np.float32)

    params = embeddings + [W1, b1, W2, b2]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def softmax_grad(logits, y_idx):
        # logits: (B, C), y_idx: (B,)
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_idx)), y_idx] -= 1.0
        return probs / len(y_idx)   # (B, C)

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / N))
    for _ in range(max_epochs):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]               # (B, 16)
            yb = y[idx]               # (B,)
            B = xb.shape[0]

            # forward: embedding sum
            emb_sum = np.zeros((B, E), dtype=np.float32)
            for pos in range(d):
                emb_sum += embeddings[pos][xb[:, pos]]   # (B, E)

            hidden_pre = emb_sum @ W1 + b1                # (B, H)
            hidden = np.maximum(hidden_pre, 0)            # ReLU
            logits = hidden @ W2 + b2                     # (B, C)

            # loss gradient
            g_logits = softmax_grad(logits, yb)           # (B, C)

            # backward
            g_W2 = hidden.T @ g_logits + L2 * W2          # (H, C)
            g_b2 = g_logits.sum(axis=0)                   # (C,)

            g_hidden = g_logits @ W2.T                    # (B, H)
            g_hidden_pre = g_hidden * (hidden_pre > 0)    # ReLU'

            g_W1 = emb_sum.T @ g_hidden_pre + L2 * W1     # (E, H)
            g_b1 = g_hidden_pre.sum(axis=0)               # (H,)

            g_emb_sum = g_hidden_pre @ W1.T               # (B, E)
            g_embeddings = [np.zeros((65, E), dtype=np.float32) for _ in range(d)]
            for pos in range(d):
                np.add.at(g_embeddings[pos], xb[:, pos], g_emb_sum)
                g_embeddings[pos] += L2 * embeddings[pos]

            grads = g_embeddings + [g_W1, g_b1, g_W2, g_b2]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] *= 0.9; m[i] += 0.1 * gr
                v[i] *= 0.999; v[i] += 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights.bin
    # header: magic, d, E, H, C (5 int32)
    # mapping: 256 uint8
    # embeddings: d * 65 * E float32 (position-major, row-major)
    # W1: E * H float32 (row-major)
    # b1: H float32
    # W2: H * C float32 (row-major)
    # b2: C float32
    header = struct.pack("<5i", MAGIC, d, E, H, C)
    mapping_bytes = byte2cls.tobytes()
    emb_bytes = b"".join(e.astype("<f4").tobytes() for e in embeddings)
    W1_bytes = W1.astype("<f4").tobytes()
    b1_bytes = b1.astype("<f4").tobytes()
    W2_bytes = W2.astype("<f4").tobytes()
    b2_bytes = b2.astype("<f4").tobytes()

    out = header + mapping_bytes + emb_bytes + W1_bytes + b1_bytes + W2_bytes + b2_bytes
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-nlm inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index 0..64). */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20 + 256) { fprintf(stderr, "weights too small\n"); return 3; }

    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x4E4C4D31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }

    unsigned char *mapping = wb + 20;
    float *embeddings = (float *)(mapping + 256);
    float *W1 = embeddings + (long)d * 65 * E;
    float *b1 = W1 + (long)E * H;
    float *W2 = b1 + H;
    float *b2 = W2 + (long)H * C;

    long expected = 20 + 256 + 4L * ((long)d * 65 * E + (long)E * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum = (float *)malloc(sizeof(float) * E);
    float *hidden = (float *)malloc(sizeof(float) * H);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(sum, 0, sizeof(float) * E);
        for (int p = 0; p < d; p++) {
            unsigned char cls = mapping[xi[p]];
            const float *emb = embeddings + ((long)p * 65 + cls) * E;
            for (int e = 0; e < E; e++) sum[e] += emb[e];
        }

        for (int h = 0; h < H; h++) {
            float val = b1[h];
            for (int e = 0; e < E; e++) val += sum[e] * W1[(long)e * H + h];
            hidden[h] = val > 0.0f ? val : 0.0f;
        }

        int best = 0;
        float best_score = -INFINITY;
        for (int c = 0; c < C; c++) {
            float val = b2[c];
            for (int h = 0; h < H; h++) val += hidden[h] * W2[(long)h * C + c];
            if (val > best_score) { best_score = val; best = c; }
        }

        unsigned char out = (unsigned char)best;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```