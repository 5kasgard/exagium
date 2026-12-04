```hypothesis
Family: label-emb (entity-embedding MLP). All 14 features are already quantized to 0–255, so we learn a small
embedding per feature value and feed the concatenated embeddings into a one-hidden-layer ReLU net.
This captures pairwise interactions more compactly than one-hot linear, and is faster than label-mlp16
because the embedding lookup replaces the large first-layer matmul. Target: dev accuracy > 0.855 with
Ir/item < 2000. If accuracy ≤ label-linear (0.8524) or cost ≥ label-mlp16 (2325 Ir/item), the hypothesis fails.
```

```python
"""label-emb: entity-embedding MLP for tabular byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Weight format (little-endian):
  uint32 magic=0x454D4231 ('EMB1')
  int32  d, E, H, C
  float32 emb[d][256][E]
  float32 W1[d*E][H] (or [C] if H==0), b1[H] (or [C])
  if H>0: float32 W2[H][C], b2[C]"""
import json, math, struct, sys

import numpy as np

E = 8          # embedding dimension
H = 32         # hidden units (0 = linear on embeddings)
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 64, 600000, 50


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
    rng = np.random.default_rng(SEED)

    # embeddings: (d, 256, E)
    emb = (rng.normal(0, 1/math.sqrt(E), (d, 256, E))).astype(np.float32)

    in_dim = d * E
    if H:
        W1 = (rng.uniform(-1, 1, (in_dim, H)) * math.sqrt(6.0 / in_dim)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [emb.reshape(-1), W1, b1, W2, b2]
    else:
        W1 = (rng.uniform(-1, 1, (in_dim, C)) * math.sqrt(6.0 / in_dim)).astype(np.float32)
        b1 = np.zeros(C, np.float32)
        params = [emb.reshape(-1), W1, b1]

    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    n = X.shape[0]
    t = 0

    def forward(Xb):
        # Xb: (B, d) uint8
        B = Xb.shape[0]
        # embedding lookup: (B, d, E)
        e = emb[Xb]                       # numpy advanced indexing
        x = e.reshape(B, in_dim)          # (B, d*E)
        if H:
            a = x @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            return logits, (x, h, a)
        else:
            logits = x @ W1 + b1
            return logits, (x,)

    def softmax_grad(logits, yb):
        S = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yb)), yb] -= 1.0
        return (P / len(yb)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X[idx], y[idx]
            logits, cache = forward(Xb)
            g = softmax_grad(logits, yb)

            if H:
                x, h, a = cache
                # grad W2, b2
                gW2 = h.T @ g + L2 * W2
                gb2 = g.sum(0)
                # grad hidden
                gh = g @ W2.T
                gh[a <= 0] = 0.0
                # grad W1, b1
                gW1 = x.T @ gh + L2 * W1
                gb1 = gh.sum(0)
                # grad embeddings
                gx = gh @ W1.T                     # (B, d*E)
                gemb_flat = np.zeros_like(emb)
                # scatter-add: for each feature j, each example i, add gx[i, j*E:(j+1)*E] to gemb_flat[j, Xb[i,j]]
                for j in range(d):
                    vals = Xb[:, j]
                    np.add.at(gemb_flat[j], vals, gx[:, j*E:(j+1)*E])
                gemb_flat = gemb_flat.ravel()
                grads = [gemb_flat, gW1, gb1, gW2, gb2]
            else:
                x, = cache
                gW1 = x.T @ g + L2 * W1
                gb1 = g.sum(0)
                gx = g @ W1.T                      # (B, d*E)
                gemb_flat = np.zeros_like(emb)
                for j in range(d):
                    vals = Xb[:, j]
                    np.add.at(gemb_flat[j], vals, gx[:, j*E:(j+1)*E])
                gemb_flat = gemb_flat.ravel()
                grads = [gemb_flat, gW1, gb1]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    out = struct.pack("<I4i", 0x454D4231, d, E, H, C)
    out += emb.astype("<f4").tobytes()
    out += params[1].astype("<f4").tobytes() + params[2].astype("<f4").tobytes()
    if H:
        out += params[3].astype("<f4").tobytes() + params[4].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-emb inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d from header). Output: 1 byte class index. */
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
    if (nw < 24) { fprintf(stderr, "bad weights (too small)\n"); return 3; }
    uint32_t magic = wb[0] | wb[1]<<8 | wb[2]<<16 | wb[3]<<24;
    if (magic != 0x454D4231) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = (int32_t)(wb[4] | wb[5]<<8 | wb[6]<<16 | wb[7]<<24);
    int E = (int32_t)(wb[8] | wb[9]<<8 | wb[10]<<16 | wb[11]<<24);
    int H = (int32_t)(wb[12] | wb[13]<<8 | wb[14]<<16 | wb[15]<<24);
    int C = (int32_t)(wb[16] | wb[17]<<8 | wb[18]<<16 | wb[19]<<24);
    if (C < 1 || C > 256 || d < 1 || E < 1 || H < 0) { fprintf(stderr, "bad header values\n"); return 3; }

    size_t emb_sz = (size_t)d * 256 * E;
    size_t in_dim = (size_t)d * E;
    size_t expected = 20 + 4*emb_sz + 4*in_dim*(H?H:C) + 4*(H?H:C);
    if (H) expected += 4*(size_t)H*C + 4*C;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: got %ld expect %zu\n", nw, expected); return 3; }

    const float *emb = (const float *)(wb + 20);
    const float *W1 = emb + emb_sz;
    const float *b1 = W1 + in_dim * (H ? H : C);
    const float *W2 = H ? b1 + H : NULL;
    const float *b2 = H ? W2 + (size_t)H * C : NULL;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = H ? malloc(sizeof(float) * H) : NULL;
    float *logits = malloc(sizeof(float) * C);
    float *emb_concat = malloc(sizeof(float) * in_dim);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // concatenate embeddings
        for (int j = 0; j < d; j++) {
            const float *src = emb + ((size_t)j * 256 + xi[j]) * E;
            memcpy(emb_concat + (size_t)j * E, src, E * sizeof(float));
        }

        if (H) {
            // hidden layer: ReLU(emb_concat * W1 + b1)
            for (int h = 0; h < H; h++) {
                float sum = b1[h];
                for (size_t k = 0; k < in_dim; k++) sum += emb_concat[k] * W1[k * H + h];
                hidden[h] = sum > 0.0f ? sum : 0.0f;
            }
            // output layer
            for (int c = 0; c < C; c++) {
                float sum = b2[c];
                for (int h = 0; h < H; h++) sum += hidden[h] * W2[(size_t)h * C + c];
                logits[c] = sum;
            }
        } else {
            // linear on embeddings
            for (int c = 0; c < C; c++) {
                float sum = b1[c];
                for (size_t k = 0; k < in_dim; k++) sum += emb_concat[k] * W1[k * C + c];
                logits[c] = sum;
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```