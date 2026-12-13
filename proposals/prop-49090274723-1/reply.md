```hypothesis
Family: label-nplm (Neural Probabilistic Language Model with position-specific embeddings).
Why: Kneser-Ney n-grams excel at exact context matching but cannot generalize across similar characters (e.g., 'a' vs 'e'). This model learns distributed embeddings for each of the 16 context positions, sums them, and passes through a small ReLU MLP. This captures sub-word regularities and positional syntax while staying fast at inference via lookup tables. The architecture mirrors Bengio et al. (2003) adapted for fixed 16-byte character context.
Failure signal: dev accuracy ≤ 0.5157 (label-kn baseline), indicating embeddings + MLP cannot surpass smoothed n-grams on this data scale.
```
```python
import json, math, struct, sys

import numpy as np

E = 64
H = 128
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 600000, 100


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
    d = card["input"]["bytes"]

    class_chars = card.get("class_chars", [])
    byte_to_vocab = np.full(256, C, dtype=np.int32)
    for idx, ch in enumerate(class_chars):
        byte_to_vocab[ord(ch)] = idx
    vocab_size = C + 1

    X_vocab = byte_to_vocab[X]
    rng = np.random.default_rng(SEED)

    emb = rng.normal(0, 0.1, (d, vocab_size, E)).astype(np.float32)
    if H:
        W1 = rng.normal(0, math.sqrt(2.0 / E), (E, H)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = rng.normal(0, math.sqrt(2.0 / H), (H, C)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [emb, W1, b1, W2, b2]
        W = H
    else:
        W1 = rng.normal(0, math.sqrt(2.0 / E), (E, C)).astype(np.float32)
        b1 = np.zeros(C, np.float32)
        params = [emb, W1, b1]
        W = C

    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X_vocab[idx]
            yb = y[idx]
            B = len(idx)

            h = np.zeros((B, E), dtype=np.float32)
            for j in range(d):
                h += emb[j, xb[:, j]]

            if H:
                a = h @ W1 + b1
                h_relu = np.maximum(a, 0)
                logits = h_relu @ W2 + b2
            else:
                logits = h @ W1 + b1

            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)

            grad_logits = probs
            grad_logits[np.arange(B), yb] -= 1.0
            grad_logits /= B

            if H:
                grad_W2 = h_relu.T @ grad_logits + L2 * W2
                grad_b2 = grad_logits.sum(0)
                grad_h_relu = grad_logits @ W2.T
                grad_a = grad_h_relu * (a > 0)
                grad_W1 = h.T @ grad_a + L2 * W1
                grad_b1 = grad_a.sum(0)
                grad_h = grad_a @ W1.T
            else:
                grad_W1 = h.T @ grad_logits + L2 * W1
                grad_b1 = grad_logits.sum(0)
                grad_h = grad_logits @ W1.T

            grad_emb = np.zeros_like(emb)
            for j in range(d):
                np.add.at(grad_emb[j], xb[:, j], grad_h)
            grad_emb += L2 * emb

            if H:
                grads = [grad_emb, grad_W1, grad_b1, grad_W2, grad_b2]
            else:
                grads = [grad_emb, grad_W1, grad_b1]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    emb_full = np.zeros((d, 256, E), dtype=np.float32)
    for bv in range(256):
        vi = byte_to_vocab[bv]
        emb_full[:, bv, :] = emb[:, vi, :]

    out = struct.pack("<5i", 0x4E504C4D, d, E, H, C)
    out += emb_full.astype("<f4").tobytes()
    out += params[1].astype("<f4").tobytes()
    out += params[2].astype("<f4").tobytes()
    if H:
        out += params[3].astype("<f4").tobytes()
        out += params[4].astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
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
    if (nw < 20 || hd[0] != 0x4E504C4D) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad weights dims\n"); return 3; }

    long W = H ? H : C;
    long expected = 20 + 4L * d * 256 * E + 4L * E * W + 4L * W + (H ? 4L * H * C + 4L * C : 0);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + (long)d * 256 * E;
    const float *b1 = W1 + (long)E * W;
    const float *W2 = H ? b1 + H : NULL;
    const float *b2 = H ? W2 + (long)H * C : NULL;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * E);
    float *hidden = H ? malloc(sizeof(float) * H) : NULL;
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int e = 0; e < E; e++) h[e] = 0.0f;
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * E;
            for (int ee = 0; ee < E; ee++) h[ee] += e[ee];
        }

        if (H) {
            for (int u = 0; u < H; u++) {
                float sum = b1[u];
                for (int e = 0; e < E; e++) sum += h[e] * W1[(long)e * H + u];
                hidden[u] = sum > 0.0f ? sum : 0.0f;
            }
            for (int c = 0; c < C; c++) {
                float sum = b2[c];
                for (int u = 0; u < H; u++) sum += hidden[u] * W2[(long)u * C + c];
                logits[c] = sum;
            }
        } else {
            for (int c = 0; c < C; c++) {
                float sum = b1[c];
                for (int e = 0; e < E; e++) sum += h[e] * W1[(long)e * C + c];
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