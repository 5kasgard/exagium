```hypothesis
Family: label-embed (per-position character embeddings + one ReLU layer). Learns dense 16×256×E embeddings capturing character similarities and positional effects, then a hidden layer of size H, then 65-class output. Should beat label-kn (0.5157) by modeling subword structure; if dev accuracy ≤0.5157 or instructions/item exceed label-kn significantly, the approach fails.
```

```python
"""label-embed: per-position embeddings + one ReLU layer for next-char prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format (little-endian):
  magic 0x454D4244 ("EMBD"), d=16, E, H, C=65 (int32 each)
  embeddings: 16 * 256 * E float32 (pos-major, then 256, then E)
  if H>0: W1[(16*E) x H], b1[H], W2[H x C], b2[C] (float32)
  else:   W1[(16*E) x C], b1[C] (float32)"""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split, then fixed)
E = 32        # embedding dimension per position
H = 128       # hidden layer size (0 for linear)
SEED = 1
LR = 3e-3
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
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Embeddings: 16 positions, each 256 x E
    emb = (rng.normal(0, 1.0 / math.sqrt(E), (d, 256, E))).astype(np.float32)

    # Hidden/output weights
    D = d * E
    if H:
        W1 = (rng.normal(0, math.sqrt(2.0 / D), (D, H))).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.normal(0, math.sqrt(2.0 / H), (H, C))).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [emb, W1, b1, W2, b2]
    else:
        W1 = (rng.normal(0, math.sqrt(2.0 / D), (D, C))).astype(np.float32)
        b1 = np.zeros(C, np.float32)
        params = [emb, W1, b1]

    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bs = xb.shape[0]

            # Forward
            # Embedding lookup: (bs, d, E)
            e = emb[xb, np.arange(256)]  # wrong; we need to index per position
            # Correct embedding lookup:
            e = np.empty((bs, d, E), np.float32)
            for j in range(d):
                e[:, j, :] = emb[j, xb[:, j]]
            flat = e.reshape(bs, D)

            if H:
                h = flat @ W1 + b1
                h_relu = np.maximum(h, 0)
                logits = h_relu @ W2 + b2
            else:
                logits = flat @ W1 + b1

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits, dtype=np.float32)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bs), yb] -= 1.0
            probs /= bs  # dL/dlogits

            # Backward
            if H:
                gW2 = h_relu.T @ probs
                gb2 = probs.sum(0)
                gh = probs @ W2.T
                gh *= (h > 0)
                gW1 = flat.T @ gh
                gb1 = gh.sum(0)
                gflat = gh @ W1.T
                # Embedding gradients
                gemb = np.zeros_like(emb)
                for j in range(d):
                    gj = gflat[:, j*E:(j+1)*E]
                    np.add.at(gemb[j], xb[:, j], gj)
                grads = [gemb, gW1 + L2 * W1, gb1, gW2 + L2 * W2, gb2]
            else:
                gW1 = flat.T @ probs
                gb1 = probs.sum(0)
                gflat = probs @ W1.T
                gemb = np.zeros_like(emb)
                for j in range(d):
                    gj = gflat[:, j*E:(j+1)*E]
                    np.add.at(gemb[j], xb[:, j], gj)
                grads = [gemb, gW1 + L2 * W1, gb1]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    out = bytearray()
    out += struct.pack("<5i", 0x454D4244, d, E, H, C)
    out += emb.astype("<f4").tobytes()
    if H:
        out += params[1].astype("<f4").tobytes()  # W1
        out += params[2].astype("<f4").tobytes()  # b1
        out += params[3].astype("<f4").tobytes()  # W2
        out += params[4].astype("<f4").tobytes()  # b2
    else:
        out += params[1].astype("<f4").tobytes()  # W1
        out += params[2].astype("<f4").tobytes()  # b1
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-embed inference: ./infer weights.bin in.rec N
 * Each input record: 16 bytes. Output: 1 byte class index (record length 1). */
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
    if (nw < 20 || hd[0] != 0x454D4244) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H < 0) { fprintf(stderr, "bad header values\n"); return 3; }
    long D = (long)d * E;
    long expected = 20;
    expected += 4L * d * 256 * E;           // embeddings
    if (H) {
        expected += 4L * (D * H + H + H * C + C);
    } else {
        expected += 4L * (D * C + C);
    }
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + d * 256 * E;
    const float *b1 = W1 + (H ? D * H : D * C);
    const float *W2 = H ? b1 + H : NULL;
    const float *b2 = H ? W2 + (long)H * C : NULL;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *flat = malloc(sizeof(float) * D);
    float *hidden = H ? malloc(sizeof(float) * H) : NULL;
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int j = 0; j < d; j++) {
            const float *src = emb + ((long)j * 256 + xi[j]) * E;
            memcpy(flat + j * E, src, E * sizeof(float));
        }

        if (H) {
            // hidden = ReLU(flat @ W1 + b1)
            for (int h = 0; h < H; h++) {
                float sum = b1[h];
                for (int jj = 0; jj < D; jj++) sum += flat[jj] * W1[(long)jj * H + h];
                hidden[h] = sum > 0 ? sum : 0;
            }
            // logits = hidden @ W2 + b2
            for (int c = 0; c < C; c++) {
                float sum = b2[c];
                for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
                logits[c] = sum;
            }
        } else {
            // logits = flat @ W1 + b1
            for (int c = 0; c < C; c++) {
                float sum = b1[c];
                for (int jj = 0; jj < D; jj++) sum += flat[jj] * W1[(long)jj * C + c];
                logits[c] = sum;
            }
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```