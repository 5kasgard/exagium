```hypothesis
Family: label-emb (shared byte embeddings + positional embeddings, summed, then linear).
Why: The 16-byte context has strong local structure; sharing embeddings across positions captures byte similarities (e.g., letters) while positional embeddings retain order. The model has ~11k parameters (vs 266k for label-linear), so it should train faster, generalize better, and infer faster.
Failure: If dev accuracy ≤ 0.3375 (label-linear) or CPU cost per item is not lower.
```

```python
"""label-emb: shared byte embeddings + positional embeddings, summed, then linear classifier.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Weights format: magic 0x454D424C, d=16, E=32, C=65; float32 byte_emb[256][E], pos_emb[d][E], W[C][E], b[C]."""
import json, math, struct, sys

import numpy as np

E = 32
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.01, 1e-4, 64, 600000, 100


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

    # parameters
    byte_emb = (rng.normal(0, 0.01, (256, E))).astype(np.float32)
    pos_emb  = (rng.normal(0, 0.01, (d, E))).astype(np.float32)
    W = (rng.normal(0, 0.01, (C, E))).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [byte_emb, pos_emb, W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            # forward: sum embeddings
            sum_emb = np.zeros((len(yb), E), np.float32)
            for j in range(d):
                sum_emb += byte_emb[xb[:, j]] + pos_emb[j]
            logits = sum_emb @ W.T + b
            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            probs /= len(yb)
            # gradients
            grad_W = probs.T @ sum_emb + L2 * W
            grad_b = probs.sum(axis=0)
            grad_sum_emb = probs @ W
            grad_byte_emb = np.zeros_like(byte_emb)
            grad_pos_emb = np.zeros_like(pos_emb)
            for j in range(d):
                np.add.at(grad_byte_emb, xb[:, j], grad_sum_emb)
                grad_pos_emb[j] += grad_sum_emb.sum(axis=0)
            grad_byte_emb += L2 * byte_emb
            grad_pos_emb += L2 * pos_emb
            grads = [grad_byte_emb, grad_pos_emb, grad_W, grad_b]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights
    magic = 0x454D424C  # 'L' 'B' 'M' 'E' little-endian
    out = struct.pack("<4i", magic, d, E, C)
    out += byte_emb.astype("<f4").tobytes()
    out += pos_emb.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-emb inference: ./infer weights.bin in.rec N
 * Weights: magic 0x454D424C, d, E, C; float32 byte_emb[256][E], pos_emb[d][E], W[C][E], b[C].
 * Input record: d bytes. Output: one byte class index. */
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
    if (nw < 16 || hd[0] != 0x454D424C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], C = hd[3];
    if (d != 16 || E != 32 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 16 + 4L * ((long)256 * E + (long)d * E + (long)C * E + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *byte_emb = (const float *)(hd + 4);
    const float *pos_emb  = byte_emb + 256 * E;
    const float *W        = pos_emb  + d * E;
    const float *b        = W        + (long)C * E;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_emb = malloc(sizeof(float) * E);
    float *logits  = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(sum_emb, 0, sizeof(float) * E);
        for (int j = 0; j < d; j++) {
            const float *be = byte_emb + xi[j] * E;
            const float *pe = pos_emb  + j * E;
            for (int e = 0; e < E; e++) sum_emb[e] += be[e] + pe[e];
        }
        for (int c = 0; c < C; c++) {
            float acc = b[c];
            const float *w = W + (long)c * E;
            for (int e = 0; e < E; e++) acc += sum_emb[e] * w[e];
            logits[c] = acc;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    free(sum_emb); free(logits);
    return 0;
}
```