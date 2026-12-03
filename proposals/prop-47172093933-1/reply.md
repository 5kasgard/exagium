```hypothesis
Using the known output alphabet (65 chars) as input tokens reduces vocabulary from 256 to 65, allowing larger positional embeddings (128-d) for the same parameter budget. A two-layer MLP on summed positional embeddings captures sequential patterns better than Kneser-Ney while staying fast: 16*128 adds + 128*65 MACs per item. If dev accuracy ≤0.5157, the task needs longer context or recurrence.
```

```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
H = 128  # hidden/embedding size
MAGIC = 0x4D4C5043  # 'CLPM'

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
    class_chars = card["class_chars"]   # list of 65 single-char strings
    C = card["classes"]                 # 65
    V = C                               # input vocab = output classes (no unknown in data)

    # build byte->class index map (0..64), default 0 (should not occur)
    b2c = np.zeros(256, dtype=np.uint8)
    for idx, ch in enumerate(class_chars):
        b2c[ord(ch)] = idx

    # load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y_bytes = np.array([r[0] for r in records(sys.argv[3])], dtype=np.uint8)
    n = X_bytes.shape[0]

    # map to class indices
    X = b2c[X_bytes]          # (n, d) uint8 in 0..64
    y = b2c[y_bytes]          # (n,)   uint8 in 0..64

    rng = np.random.default_rng(SEED)
    # init embeddings T[d, V, H]
    T = (rng.normal(0, math.sqrt(6.0 / (V * H)), size=(d, V, H))).astype(np.float32)
    b1 = np.zeros(H, dtype=np.float32)
    W2 = (rng.normal(0, math.sqrt(6.0 / H), size=(H, C))).astype(np.float32)
    b2 = np.zeros(C, dtype=np.float32)

    params = [T, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bs = xb.shape[0]

            # forward
            h = np.zeros((bs, H), dtype=np.float32)
            for pos in range(d):
                h += T[pos, xb[:, pos]]
            h += b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2

            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits, dtype=np.float32)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bs), yb] -= 1.0
            probs /= bs

            # backward
            gW2 = h_relu.T @ probs + L2 * W2
            gb2 = probs.sum(axis=0)
            gh_relu = probs @ W2.T
            gh = gh_relu * (h > 0)
            gb1 = gh.sum(axis=0)
            gT = np.zeros_like(T)
            for pos in range(d):
                np.add.at(gT[pos], xb[:, pos], gh)

            grads = [gT, gb1, gW2, gb2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights
    with open(sys.argv[4], "wb") as f:
        f.write(struct.pack("<5I", MAGIC, d, V, H, C))
        f.write(b2c.tobytes())                    # 256 bytes mapping
        f.write(T.astype("<f4").tobytes())        # d * V * H floats
        f.write(b1.astype("<f4").tobytes())       # H
        f.write(W2.astype("<f4").tobytes())       # H * C
        f.write(b2.astype("<f4").tobytes())       # C

if __name__ == "__main__":
    main()
```

```c
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    uint8_t *w = slurp(argv[1], &nw);
    uint32_t *hd = (uint32_t *)w;
    if (nw < 20 || hd[0] != 0x4D4C5043) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], V = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || V != 65 || C != 65 || H != 128) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 20 + 256 + (size_t)d * V * H * 4 + H * 4 + (size_t)H * C * 4 + C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    uint8_t *map = w + 20;
    float *T = (float *)(w + 20 + 256);
    float *b1 = T + (size_t)d * V * H;
    float *W2 = b1 + H;
    float *b2 = W2 + (size_t)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(H * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(h, 0, H * sizeof(float));
        for (int p = 0; p < d; p++) {
            uint8_t cls = map[xi[p]];
            const float *tp = T + ((size_t)p * V + cls) * H;
            for (int j = 0; j < H; j++) h[j] += tp[j];
        }
        for (int j = 0; j < H; j++) {
            float v = h[j] + b1[j];
            h[j] = v > 0 ? v : 0;
        }
        for (int c = 0; c < C; c++) scores[c] = b2[c];
        for (int j = 0; j < H; j++) {
            float hj = h[j];
            if (hj != 0) {
                const float *w2j = W2 + (size_t)j * C;
                for (int c = 0; c < C; c++) scores[c] += hj * w2j[c];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```