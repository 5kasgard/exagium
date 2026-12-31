```hypothesis
Family: label-posembed-mlp. Learned positional embeddings (16 positions × 256 bytes × 32 dim) summed into a single vector, then a one-hidden-layer ReLU MLP (64 units) to 65 classes. Position-specific embeddings capture the strong positional statistics of character sequences; the MLP models nonlinear interactions. Expect to surpass label-linear/mlp16 and approach label-kn (0.5157) by generalizing better than n-gram counts. Failure mode: if dev accuracy stays below 0.45, the model lacks capacity or the positional embedding does not help.
```
```python
"""label-posembed-mlp: positional embeddings + one-hidden-layer MLP.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

EMB_DIM = 32
HIDDEN = 64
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
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]  # 16

    rng = np.random.default_rng(SEED)

    # positional embeddings: [d, 256, EMB_DIM]
    pos_emb = (rng.normal(0, 0.01, (d, 256, EMB_DIM))).astype(np.float32)

    # MLP weights
    W1 = (rng.normal(0, math.sqrt(2.0 / EMB_DIM), (EMB_DIM, HIDDEN))).astype(np.float32)
    b1 = np.zeros(HIDDEN, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / HIDDEN), (HIDDEN, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [pos_emb, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X_bytes.shape[0]
    t = 0

    def softmax_grad(logits, targets):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(targets)), targets] -= 1.0
        return (probs / len(targets)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X_bytes[idx]
            yy = y[idx]

            # forward
            # gather embeddings: [B, d, EMB_DIM]
            emb = pos_emb[np.arange(d), xb.T].transpose(1, 0, 2)  # (B, d, EMB_DIM)
            h = emb.sum(axis=1)  # (B, EMB_DIM)
            a1 = h @ W1 + b1
            h1 = np.maximum(a1, 0)
            logits = h1 @ W2 + b2

            # backward
            g_logits = softmax_grad(logits, yy)  # (B, C)
            g_W2 = h1.T @ g_logits + L2 * W2
            g_b2 = g_logits.sum(0)
            g_h1 = g_logits @ W2.T
            g_h1[a1 <= 0] = 0
            g_W1 = h.T @ g_h1 + L2 * W1
            g_b1 = g_h1.sum(0)
            g_h = g_h1 @ W1.T  # (B, EMB_DIM)

            # gradient for positional embeddings
            g_pos_emb = np.zeros_like(pos_emb)
            # for each position j, add g_h[b] to the embedding of byte xb[b, j]
            for j in range(d):
                bytes_j = xb[:, j]
                np.add.at(g_pos_emb[j], bytes_j, g_h)

            grads = [g_pos_emb, g_W1, g_b1, g_W2, g_b2]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights: magic, d, EMB_DIM, HIDDEN, C
    magic = 0x50454D31  # 'PEM1'
    header = struct.pack("<5i", magic, d, EMB_DIM, HIDDEN, C)
    # pos_emb: (d, 256, EMB_DIM) -> flatten to (d*256*EMB_DIM,)
    body = pos_emb.astype("<f4").tobytes()
    body += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    body += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```
```c
/* label-posembed-mlp inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output: 1 byte class index. */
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 20 || hd[0] != 0x50454D31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20L + 4L * ((long)d * 256 * E + (long)E * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *pos_emb = (const float *)(hd + 5);
    const float *W1 = pos_emb + (long)d * 256 * E;
    const float *b1 = W1 + (long)E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * E);
    float *h1 = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // sum positional embeddings
        memset(h, 0, sizeof(float) * E);
        for (int j = 0; j < d; j++) {
            const float *e = pos_emb + ((long)j * 256 + xi[j]) * E;
            for (int eidx = 0; eidx < E; eidx++) h[eidx] += e[eidx];
        }

        // hidden layer
        for (int u = 0; u < H; u++) {
            float sum = b1[u];
            for (int eidx = 0; eidx < E; eidx++) sum += h[eidx] * W1[(long)eidx * H + u];
            h1[u] = sum > 0 ? sum : 0;
        }

        // output layer
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < H; u++) sum += h1[u] * W2[(long)u * C + c];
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