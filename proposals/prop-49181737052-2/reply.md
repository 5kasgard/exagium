```hypothesis
Family: label-emb (embedding-based linear model). Each of the 14 features gets a small learned embedding (size 4 for categorical, 1 for ordinal). Concatenated embeddings feed a single linear layer. This factorizes the per-feature one-hot weights, adding capacity for interactions while keeping parameters ~10k and inference a few hundred FLOPs. It should beat label-linear (0.8524) on dev accuracy with similar CPU cost. Failure: dev accuracy ≤ 0.8524 or instructions/item > 1000.
```
```python
import json, math, struct, sys

import numpy as np

# Embedding sizes: 4 for categorical, 1 for ordinal
E_PER_TYPE = {"categorical": 4, "ordinal": 1}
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
    C = card["classes"]
    types = card["input"]["types"]
    d = len(types)

    # Embedding sizes per feature
    E_list = [E_PER_TYPE[t] for t in types]
    total_E = sum(E_list)

    rng = np.random.default_rng(SEED)

    # Initialize embeddings: for each feature, 256 x E_list[j]
    embeddings = []
    for j, Ej in enumerate(E_list):
        # Small random initialization
        scale = math.sqrt(6.0 / (256 + Ej))
        E = (rng.uniform(-1, 1, (256, Ej)) * scale).astype(np.float32)
        embeddings.append(E)

    # Final linear layer: total_E -> C
    scale = math.sqrt(6.0 / (total_E + C))
    W = (rng.uniform(-1, 1, (total_E, C)) * scale).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)

    params = embeddings + [W, b]
    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    t = 0

    # Precompute feature offsets in concatenated embedding vector
    offsets = np.cumsum([0] + E_list[:-1])

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)

            # Build concatenated embeddings for batch
            # Result: (B, total_E)
            concat = np.zeros((len(idx), total_E), dtype=np.float32)
            for j in range(d):
                off = offsets[j]
                Ej = E_list[j]
                concat[:, off:off+Ej] = embeddings[j][xb[:, j]]

            # Forward
            logits = concat @ W + b                        # (B, C)
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            grad_logits = (probs / len(yb)).astype(np.float32)  # (B, C)

            # Gradients
            grad_W = concat.T @ grad_logits + L2 * W
            grad_b = grad_logits.sum(axis=0)
            grad_concat = grad_logits @ W.T                 # (B, total_E)

            # Gradients for each embedding table
            grad_embeddings = []
            for j in range(d):
                off = offsets[j]
                Ej = E_list[j]
                # grad_concat[:, off:off+Ej] is (B, Ej)
                # xb[:, j] is (B,) indices 0..255
                # We need to accumulate into (256, Ej)
                g = np.zeros((256, Ej), dtype=np.float32)
                np.add.at(g, xb[:, j], grad_concat[:, off:off+Ej])
                grad_embeddings.append(g)

            grads = grad_embeddings + [grad_W, grad_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights.bin
    # Magic: 0x454D424C ("L B M E" little-endian)
    # d, C, total_E, then E_list[d], then embeddings[d][256][E], then W[total_E][C], b[C]
    out = struct.pack("<5i", 0x454D424C, d, C, total_E, 0)  # last 0 reserved
    out += struct.pack(f"<{d}i", *E_list)
    for j in range(d):
        out += embeddings[j].astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-emb inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: 1 byte class index. */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x454D424C) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], C = hd[2], total_E = hd[3];
    if (d < 1 || C < 1 || C > 256 || total_E < 1) { fprintf(stderr, "bad header\n"); return 3; }
    int32_t *E_list = (int32_t *)(hd + 5);
    /* Expected size: 20 + 4*d + sum_j(256*E_list[j]*4) + total_E*C*4 + C*4 */
    long expected = 20L + 4L * d;
    for (int j = 0; j < d; j++) expected += 256L * E_list[j] * 4;
    expected += (long)total_E * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *emb_tables = (const float *)(E_list + d);
    const float *W = emb_tables;
    for (int j = 0; j < d; j++) W += 256L * E_list[j];
    const float *b = W + (long)total_E * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *concat = malloc(sizeof(float) * total_E);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        int off = 0;
        for (int j = 0; j < d; j++) {
            int Ej = E_list[j];
            const float *emb = emb_tables + 256L * Ej * (long)j; // wrong! need cumulative offset
        }
        /* Fix: compute cumulative offsets */
        const float *emb_ptr = emb_tables;
        off = 0;
        for (int j = 0; j < d; j++) {
            int Ej = E_list[j];
            const float *row = emb_ptr + (long)xi[j] * Ej;
            for (int e = 0; e < Ej; e++) concat[off++] = row[e];
            emb_ptr += 256L * Ej;
        }

        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int e = 0; e < total_E; e++) {
            float val = concat[e];
            for (int c = 0; c < C; c++) scores[c] += val * W[(long)e * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```