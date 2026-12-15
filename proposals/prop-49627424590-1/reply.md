```hypothesis
Family label-lbl: log-bilinear character language model (Mnih & Hinton 2007). Each of the 16 context positions has a learned embedding table (256 × D); the context vector is the sum of the 16 looked-up embeddings. Prediction is a dot product with 65 output embeddings (D × 65) followed by argmax. This factorizes the n-gram distribution, generalizing across similar characters and positions while capturing order-16 dependencies. On tinyshakespeare it should exceed label-kn's 0.5157 dev accuracy at ~5k Ir/item. Failure: dev accuracy ≤ 0.50 or Ir/item > 15k.
```
```python
"""Log-bilinear character language model (label-lbl).
python3 -s -P train.py card.json train.in train.key weights.bin
Learns position-specific embeddings (16 x 256 x D) and output embeddings (65 x D).
Adam lr=3e-3, L2=1e-4, batch=128, epochs=min(50, ceil(300000/n)). D=48.
Deterministic seed=1, single thread, numpy only."""
import json, math, struct, sys

import numpy as np

D = 48
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 128, 300000, 50

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = b"".join(records(sys.argv[2]))
    y_bytes = b"".join(records(sys.argv[3]))
    d = card["input"]["bytes"]
    C = card["classes"]
    n = len(X_bytes) // d
    X = np.frombuffer(X_bytes, dtype=np.uint8).reshape(n, d)
    y = np.frombuffer(y_bytes, dtype=np.uint8).astype(np.int64)

    rng = np.random.default_rng(SEED)
    # pos_emb: [d, 256, D], out_emb: [D, C]
    pos_emb = (rng.normal(0, 0.01, (d, 256, D)).astype(np.float32))
    out_emb = (rng.normal(0, 0.01, (D, C)).astype(np.float32))
    params = [pos_emb, out_emb]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # [B, d]
            yb = y[idx]          # [B]
            B = len(yb)

            # Forward: sum position embeddings -> [B, D]
            h = np.zeros((B, D), dtype=np.float32)
            for j in range(d):
                h += pos_emb[j, xb[:, j]]   # broadcast add

            # Scores: h @ out_emb -> [B, C]
            scores = h @ out_emb

            # Softmax + cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            probs /= B  # [B, C] gradient wrt scores

            # Gradients
            grad_out = h.T @ probs                     # [D, C]
            grad_h = probs @ out_emb.T                 # [B, D]
            grad_pos = np.zeros_like(pos_emb)          # [d, 256, D]
            for j in range(d):
                # scatter-add grad_h into grad_pos[j, xb[:, j], :]
                np.add.at(grad_pos[j], xb[:, j], grad_h)

            grads = [grad_pos + L2 * pos_emb, grad_out + L2 * out_emb]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, D, C, then pos_emb (d*256*D), out_emb (D*C)
    # All float32 little-endian
    magic = 0x4C424C31  # "LBL1"
    out = struct.pack("<4i", magic, d, D, C)
    out += pos_emb.astype("<f4").tobytes()
    out += out_emb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Log-bilinear language model inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index 0..64).
 * Weights format: int32 magic(0x4C424C31), d, D, C; float32 pos_emb[d][256][D], out_emb[D][C]. */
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
    if (nw < 16 || hd[0] != 0x4C424C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (d != 16 || C != 65 || D <= 0 || D > 256 ||
        nw != 16 + 4L * ((long)d * 256 * D + (long)D * C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *pos_emb = (const float *)(hd + 4);
    const float *out_emb = pos_emb + (long)d * 256 * D;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * D);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // h = sum_j pos_emb[j, xi[j], :]
        memset(h, 0, sizeof(float) * D);
        for (int j = 0; j < d; j++) {
            const float *e = pos_emb + ((long)j * 256 + xi[j]) * D;
            for (int u = 0; u < D; u++) h[u] += e[u];
        }

        // scores[c] = dot(h, out_emb[:, c])
        for (int c = 0; c < C; c++) {
            float sum = 0.0f;
            for (int u = 0; u < D; u++) sum += h[u] * out_emb[(long)u * C + c];
            scores[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```