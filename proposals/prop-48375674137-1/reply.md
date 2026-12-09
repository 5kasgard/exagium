```hypothesis
Family: label-emb (positional embeddings + tiny MLP). Replaces one-hot tables with learned 32-dim embeddings per byte position, then a 64-unit ReLU layer to 65 classes. Embeddings capture character similarities (e.g., vowels cluster) and reduce parameters vs. one-hot linear (164k vs 266k). Should exceed Kneser-Ney's 0.5157 by modeling nonlinear interactions in 16-byte context. Failure: dev accuracy ≤ 0.5157 or inference cost > label-linear.
```
```python
"""label-emb: positional embeddings + one hidden ReLU layer for next-char prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format (little-endian):
  magic=0x454D424C, d=16, E=32, H=64, C=65
  embed[d][256][E] float32
  W1[(d*E)][H] float32, b1[H] float32
  W2[H][C] float32, b2[C] float32"""
import json, math, struct, sys

import numpy as np

E, H = 32, 64
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x454D424C  # 'L','B','M','E' little-endian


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

    # embeddings: d x 256 x E
    embed = (rng.normal(0, 0.01, (d, 256, E))).astype(np.float32)
    # MLP: (d*E) -> H -> C
    k = d * E
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [embed, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(Xb):
        # Xb: (B, d) uint8
        B = Xb.shape[0]
        # gather embeddings
        emb = embed[np.arange(d), Xb.T].transpose(1, 0, 2).reshape(B, k)  # (B, k)
        h = emb @ W1 + b1
        h = np.maximum(h, 0)
        logits = h @ W2 + b2
        return emb, h, logits

    def backward(emb, h, logits, yb):
        B = len(yb)
        # softmax + cross-entropy gradient
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(B), yb] -= 1.0
        probs /= B  # (B, C)

        # W2, b2
        gW2 = h.T @ probs + L2 * W2
        gb2 = probs.sum(axis=0)
        # backprop to h
        gh = probs @ W2.T
        gh[h <= 0] = 0  # ReLU grad
        # W1, b1
        gW1 = emb.T @ gh + L2 * W1
        gb1 = gh.sum(axis=0)
        # backprop to embeddings
        gemb = (gh @ W1.T).reshape(B, d, E)
        # scatter-add to embed gradients
        gembed = np.zeros_like(embed)
        np.add.at(gembed, (np.arange(d), Xb.T), gemb.transpose(1, 0, 2))
        gembed += L2 * embed
        return [gembed, gW1, gb1, gW2, gb2]

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X[idx], y[idx]
            emb, h, logits = forward(Xb)
            grads = backward(emb, h, logits, yb)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    out = struct.pack("<5i", MAGIC, d, E, H, C)
    out += embed.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-emb inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index 0..64).
 * Weights format (little-endian):
 *   magic=0x454D424C, d, E, H, C (int32)
 *   embed[d][256][E] float32
 *   W1[(d*E)][H] float32, b1[H] float32
 *   W2[H][C] float32, b2[C] float32 */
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
    if (nw < 20 || hd[0] != 0x454D424C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || E != 32 || H != 64 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long k = d * E;
    long expected = 20 + 4L * ((long)d * 256 * E + k * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *embed = (const float *)(hd + 5);
    const float *W1 = embed + (long)d * 256 * E;
    const float *b1 = W1 + k * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_concat = malloc(sizeof(float) * k);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }

        // concatenate embeddings
        for (int j = 0; j < d; j++) {
            const float *src = embed + ((long)j * 256 + xi[j]) * E;
            memcpy(emb_concat + j * E, src, E * sizeof(float));
        }

        // hidden layer: ReLU(emb_concat @ W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int kk = 0; kk < k; kk++) sum += emb_concat[kk] * W1[(long)kk * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // output layer: hidden @ W2 + b2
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