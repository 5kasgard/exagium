```hypothesis
A feedforward network with per-position byte embeddings and one ReLU hidden layer captures character n-gram statistics while generalizing via dense embeddings, achieving >0.52 dev accuracy (beating label-kn's 0.5157). If dev accuracy ≤0.5157, the hypothesis fails.
```
```python
"""Feedforward network with per-position 256-vocab embeddings and one hidden ReLU layer.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy+stdlib only.
Weights format: magic 0x464E4E31, d=16, E=8, H=64, C=65; then float32 arrays:
emb[16][256][E], W1[16*E][H], b1[H], W2[H][C], b2[C] (all little-endian)."""
import json, math, struct, sys

import numpy as np

# hyperparameters (chosen on tuning split, then trained on all train)
E = 8          # embedding size per position
H = 64         # hidden layer size
SEED = 1
LR = 1e-3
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
    class_bytes = [c.encode('utf-8')[0] for c in card["class_chars"]]
    byte_to_idx = {b: i for i, b in enumerate(class_bytes)}

    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y_raw = np.array([byte_to_idx[r[0]] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_raw.shape[0]

    rng = np.random.default_rng(SEED)

    # parameters
    emb = [rng.normal(0, 0.01, (256, E)).astype(np.float32) for _ in range(d)]
    W1 = rng.normal(0, math.sqrt(2.0 / (d * E)), (d * E, H)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = rng.normal(0, math.sqrt(2.0 / H), (H, C)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = emb + [W1, b1, W2, b2]
    shapes = [p.shape for p in params]
    flat_params = np.concatenate([p.ravel() for p in params])
    flat_grads = np.zeros_like(flat_params)
    m = np.zeros_like(flat_params)
    v = np.zeros_like(flat_params)
    t = 0

    def unpack(flat):
        out = []
        idx = 0
        for shp in shapes:
            sz = int(np.prod(shp))
            out.append(flat[idx:idx+sz].reshape(shp))
            idx += sz
        return out

    def pack(arrays):
        return np.concatenate([a.ravel() for a in arrays])

    def forward_backward(X_batch, y_batch):
        B = X_batch.shape[0]
        # embedding lookup
        emb_concat = np.zeros((B, d * E), np.float32)
        for j in range(d):
            emb_concat[:, j*E:(j+1)*E] = emb[j][X_batch[:, j]]
        # hidden layer
        pre = emb_concat @ W1 + b1
        hidden = np.maximum(pre, 0)
        # output
        logits = hidden @ W2 + b2
        # softmax cross-entropy
        logits -= logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(B), y_batch] -= 1.0
        dlogits = probs / B

        # gradients
        dW2 = hidden.T @ dlogits + L2 * W2
        db2 = dlogits.sum(axis=0)
        dhidden = dlogits @ W2.T
        dhidden[pre <= 0] = 0
        dW1 = emb_concat.T @ dhidden + L2 * W1
        db1 = dhidden.sum(axis=0)
        demb_concat = dhidden @ W1.T

        demb = [np.zeros_like(e) for e in emb]
        for j in range(d):
            np.add.at(demb[j], X_batch[:, j], demb_concat[:, j*E:(j+1)*E])

        grads = demb + [dW1, db1, dW2, db2]
        return pack(grads)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_raw[idx], y_raw[idx]
            gr = forward_backward(Xb, yb)
            t += 1
            m = 0.9 * m + 0.1 * gr
            v = 0.999 * v + 0.001 * gr * gr
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            flat_params -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        emb, W1, b1, W2, b2 = unpack(flat_params)

    # write weights
    out = struct.pack("<5I", 0x464E4E31, d, E, H, C)
    for e in emb:
        out += e.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Feedforward net with per-position embeddings: ./infer weights.bin in.rec N */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x464E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || E != 8 || H != 64 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20 + 4L*( (long)d*256*E + (long)d*E*H + H + (long)H*C + C );
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *emb = p; p += (long)d * 256 * E;
    const float *W1 = p; p += (long)d * E * H;
    const float *b1 = p; p += H;
    const float *W2 = p; p += (long)H * C;
    const float *b2 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *concat = malloc(sizeof(float) * d * E);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // embedding concat
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * E;
            memcpy(concat + j*E, e, E * sizeof(float));
        }
        // hidden = relu(concat @ W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int m = 0; m < d*E; m++) sum += concat[m] * W1[(long)m * H + h];
            hidden[h] = sum > 0 ? sum : 0;
        }
        // logits = hidden @ W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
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