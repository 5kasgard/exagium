```hypothesis
Family: label-embed (position-wise byte embeddings + linear head). TinyShakespeare characters have semantic structure (letters, punctuation, whitespace) that one-hot encoding ignores. Learning 8-d embeddings per position captures similarity (e.g., 'a'≈'b', 'A'≈'a') and compresses 16×256→128 features, yielding higher accuracy than label-linear at ~30× fewer multiply-adds per item. If dev accuracy ≤0.3375 or Ir/item ≥7000, the hypothesis fails.
```
```python
"""label-embed: Position-wise byte embeddings + linear classifier for next-char prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, stdlib+numpy only.
Embeds each of 16 positions × 256 byte values into D=8 dimensions, concatenates to 128-d vector,
then linear layer to 65 classes. Trained with Adam (lr=3e-3, L2=1e-4, batch=64, epochs≤100).
Weights format: magic(0x45444245), d=16, D=8, C=65; float32 E[d][256][D], W[D*d][C], b[C]."""
import json, math, struct, sys

import numpy as np

D = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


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

    # Embeddings: [d, 256, D]
    E = (rng.normal(0, 0.01, (d, 256, D))).astype(np.float32)
    # Linear head: [d*D, C]
    W = (rng.normal(0, math.sqrt(2.0 / (d * D)), (d * D, C))).astype(np.float32)
    b = np.zeros(C, np.float32)

    params = [E, W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xi, yy = X[idx], y[idx]
            bs = len(yy)

            # Forward: embed and concatenate
            # emb shape: [bs, d, D] -> [bs, d*D]
            emb = E[np.arange(d)[None, :], xi[:, :, None], np.arange(D)[None, None, :]]  # [bs, d, D]
            z = emb.reshape(bs, d * D)  # [bs, d*D]
            logits = z @ W + b  # [bs, C]

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bs), yy] -= 1.0
            grad_logits = (probs / bs).astype(np.float32)  # [bs, C]

            # Gradients
            grad_W = z.T @ grad_logits + L2 * W  # [d*D, C]
            grad_b = grad_logits.sum(axis=0)     # [C]
            grad_z = grad_logits @ W.T           # [bs, d*D]
            grad_emb = grad_z.reshape(bs, d, D)  # [bs, d, D]

            # Accumulate embedding gradients: [d, 256, D]
            grad_E = np.zeros_like(E)
            for j in range(d):
                np.add.at(grad_E[j], xi[:, j], grad_emb[:, j, :])

            grads = [grad_E, grad_W, grad_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, D, C; E[d][256][D], W[d*D][C], b[C]
    magic = 0x45444245  # 'EBDE' little-endian
    out = struct.pack("<4i", magic, d, D, C)
    out += E.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-embed: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class (argmax).
 * Weights: magic(0x45444245), int32 d, D, C; float32 E[d][256][D], W[d*D][C], b[C]. */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x45444245) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (d != 16 || D != 8 || C != 65 || C < 1 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * D + (long)d * D * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *E = (const float *)(hd + 4);
    const float *W = E + (long)d * 256 * D;
    const float *b = W + (long)d * D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d * D);
    float *sc = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Concatenate embeddings: z = [E[0][xi[0]], E[1][xi[1]], ..., E[d-1][xi[d-1]]]
        for (int j = 0; j < d; j++) {
            const float *e = E + ((long)j * 256 + xi[j]) * D;
            float *zj = z + j * D;
            for (int u = 0; u < D; u++) zj[u] = e[u];
        }

        // Linear: sc = z @ W + b
        for (int c = 0; c < C; c++) sc[c] = b[c];
        for (int u = 0; u < d * D; u++) {
            float zu = z[u];
            if (zu != 0.0f) {
                const float *wu = W + (long)u * C;
                for (int c = 0; c < C; c++) sc[c] += zu * wu[c];
            }
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```