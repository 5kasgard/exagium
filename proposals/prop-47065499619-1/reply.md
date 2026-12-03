```hypothesis
A position-aware embedding MLP: each of the 16 context positions has its own 256×E embedding table; embeddings are concatenated (16·E) and fed to one ReLU hidden layer (H) then a linear output layer (65). This preserves order information lost by bag-of-words models, learns distributed n-gram features, and is far smaller/faster than a transformer. It should beat interpolated Kneser-Ney (0.5157 dev accuracy) because neural embeddings generalize better on sparse 16-byte contexts. Failure: dev accuracy ≤ 0.52.
```
```python
"""Position-aware embedding MLP for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters chosen on tuning split (last 20% of train.in)
E = 32          # embedding dimension per position
H = 128         # hidden layer size
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 64
EPOCHS = 20
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8
MAGIC = 0x4D4C5031  # 'MLP1'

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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Parameters: embeddings [d, 256, E], W1 [d*E, H], b1 [H], W2 [H, C], b2 [C]
    emb = (rng.normal(0, 1/math.sqrt(E), (d, 256, E))).astype(np.float32)
    W1 = (rng.normal(0, math.sqrt(2/(d*E)), (d*E, H))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.normal(0, math.sqrt(2/H), (H, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2]
    shapes = [p.shape for p in params]
    flat = np.concatenate([p.ravel() for p in params])
    m = np.zeros_like(flat)
    v = np.zeros_like(flat)

    def unpack(flat_arr):
        out, idx = [], 0
        for shp in shapes:
            sz = int(np.prod(shp))
            out.append(flat_arr[idx:idx+sz].reshape(shp))
            idx += sz
        return out

    def pack(param_list):
        return np.concatenate([p.ravel() for p in param_list])

    def loss_grad(emb, W1, b1, W2, b2, xb, yb):
        bs = xb.shape[0]
        # Embedding lookup: [bs, d, E]
        x_emb = emb[xb]                       # (bs, d, E)
        x_cat = x_emb.reshape(bs, d*E)        # (bs, d*E)
        # Hidden layer
        h_pre = x_cat @ W1 + b1               # (bs, H)
        h = np.maximum(h_pre, 0)              # ReLU
        # Output
        logits = h @ W2 + b2                  # (bs, C)
        # Softmax + cross-entropy gradient
        logits -= logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(bs), yb] -= 1.0
        probs /= bs                            # (bs, C)
        # Gradients
        gW2 = h.T @ probs + L2 * W2            # (H, C)
        gb2 = probs.sum(axis=0)                # (C,)
        gh = probs @ W2.T                      # (bs, H)
        gh[h_pre <= 0] = 0                     # ReLU backprop
        gW1 = x_cat.T @ gh + L2 * W1           # (d*E, H)
        gb1 = gh.sum(axis=0)                   # (H,)
        # Embedding gradients: scatter-add
        gemb = np.zeros_like(emb)
        gh_emb = gh @ W1.T                     # (bs, d*E)
        gh_emb = gh_emb.reshape(bs, d, E)
        # Vectorized scatter using np.add.at
        for j in range(d):
            np.add.at(gemb[j], xb[:, j], gh_emb[:, j])
        gemb += L2 * emb
        return pack([gemb, gW1, gb1, gW2, gb2]), float(-np.log(probs[np.arange(bs), yb] + 1e-12).mean())

    t = 0
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        epoch_loss = 0.0
        batches = 0
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            grad, loss = loss_grad(*unpack(flat), xb, yb)
            epoch_loss += loss
            batches += 1
            t += 1
            m = BETA1 * m + (1 - BETA1) * grad
            v = BETA2 * v + (1 - BETA2) * (grad * grad)
            m_hat = m / (1 - BETA1 ** t)
            v_hat = v / (1 - BETA2 ** t)
            flat -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    # Pack final parameters
    emb, W1, b1, W2, b2 = unpack(flat)
    # Write weights.bin
    out = struct.pack("<5i", MAGIC, d, E, H, C)
    out += emb.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Position-aware embedding MLP inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index). */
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
    if (nw < 20 || hd[0] != 0x4D4C5031) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20L + (long)d * 256 * E + (long)d * E * H + H + (long)H * C + C;
    if (nw != 20 + expected * 4) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, 20 + expected * 4); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + (long)d * 256 * E;
    const float *b1 = W1 + (long)d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = (float *)malloc(sizeof(float) * H);
    float *logits = (float *)malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Concatenate embeddings
        for (int h = 0; h < H; h++) hidden[h] = b1[h];
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * E;
            for (int h = 0; h < H; h++) {
                float sum = 0.0f;
                for (int eidx = 0; eidx < E; eidx++) sum += e[eidx] * W1[((long)j * E + eidx) * H + h];
                hidden[h] += sum;
            }
        }
        // ReLU
        for (int h = 0; h < H; h++) if (hidden[h] < 0.0f) hidden[h] = 0.0f;

        // Output layer
        for (int c = 0; c < C; c++) logits[c] = b2[c];
        for (int h = 0; h < H; h++) {
            float hv = hidden[h];
            for (int c = 0; c < C; c++) logits[c] += hv * W2[(long)h * C + c];
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```