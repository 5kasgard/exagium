```hypothesis
Family: label-hashngram (hashed n-gram linear). Adds 15 hashed bigram features to the 16 unigrams, capturing local character dependencies (e.g., "th", "he") crucial for next-char prediction. Fixed hash size 16384, trained with sparse Adam. Expected to beat label-linear (0.3375) on dev. If dev accuracy ≤ 0.34, n-gram features don't help enough.
```
```python
import json, struct, sys

import numpy as np

F = 16384
MASK = F - 1
SEED = 1
LR = 0.01
L2 = 1e-5
BATCH = 64
EPOCHS = 20


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def hash1(pos, byte):
    x = (pos << 8) | byte
    x = (x * 0x9e3779b9) & 0xFFFFFFFF
    return x & MASK


def hash2(pos, byte1, byte2):
    x = (pos << 16) | (byte1 << 8) | byte2
    x = (x * 0x9e3779b9) & 0xFFFFFFFF
    return x & MASK


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    W = np.zeros((F, C), dtype=np.float32)
    b = np.zeros(C, dtype=np.float32)
    m_W = np.zeros((F, C), dtype=np.float32)
    v_W = np.zeros((F, C), dtype=np.float32)
    m_b = np.zeros(C, dtype=np.float32)
    v_b = np.zeros(C, dtype=np.float32)

    # Precompute feature indices for all examples
    all_feats = np.zeros((n, 31), dtype=np.uint32)
    for i in range(n):
        xi = X[i]
        idx = 0
        for j in range(d):
            all_feats[i, idx] = hash1(j, xi[j])
            idx += 1
        for j in range(d - 1):
            all_feats[i, idx] = hash2(j, xi[j], xi[j + 1])
            idx += 1

    t = 0
    beta1, beta2 = 0.9, 0.999
    grad_W = np.zeros((F, C), dtype=np.float32)
    visited = np.zeros(F, dtype=np.bool_)
    active_list = []

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            batch_size = len(idx)
            grad_b = np.zeros(C, dtype=np.float32)
            active_list.clear()

            for i in idx:
                feats = all_feats[i]
                yi = y[i]

                scores = b + W[feats].sum(axis=0)
                scores -= scores.max()
                exp_scores = np.exp(scores)
                probs = exp_scores / exp_scores.sum()
                probs[yi] -= 1.0
                probs /= batch_size

                for f in feats:
                    if not visited[f]:
                        visited[f] = True
                        active_list.append(f)
                    grad_W[f] += probs
                grad_b += probs

            t += 1
            for f in active_list:
                g = grad_W[f]
                m_W[f] = beta1 * m_W[f] + (1 - beta1) * g
                v_W[f] = beta2 * v_W[f] + (1 - beta2) * g * g
                m_hat = m_W[f] / (1 - beta1 ** t)
                v_hat = v_W[f] / (1 - beta2 ** t)
                W[f] -= LR * (m_hat / (np.sqrt(v_hat) + 1e-8) + L2 * W[f])
                grad_W[f] = 0
                visited[f] = False

            m_b = beta1 * m_b + (1 - beta1) * grad_b
            v_b = beta2 * v_b + (1 - beta2) * grad_b * grad_b
            m_hat_b = m_b / (1 - beta1 ** t)
            v_hat_b = v_b / (1 - beta2 ** t)
            b -= LR * (m_hat_b / (np.sqrt(v_hat_b) + 1e-8) + L2 * b)

    magic = 0x4C474E48  # "LGNH"
    out = struct.pack("<Iiii", magic, d, F, C)
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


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

static inline uint32_t hash1(uint32_t pos, uint32_t byte, uint32_t mask) {
    uint32_t x = (pos << 8) | byte;
    x = x * 0x9e3779b9;
    return x & mask;
}

static inline uint32_t hash2(uint32_t pos, uint32_t byte1, uint32_t byte2, uint32_t mask) {
    uint32_t x = (pos << 16) | (byte1 << 8) | byte2;
    x = x * 0x9e3779b9;
    return x & mask;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x4C474E48) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], C = hd[3];
    if (d != 16 || F != 16384 || C < 1 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * F * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W = (const float *)(wb + 16);
    const float *b = (const float *)(wb + 16 + 4L * F * C);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    uint32_t mask = F - 1;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memcpy(scores, b, sizeof(float) * C);
        for (int j = 0; j < d; j++) {
            uint32_t h = hash1(j, xi[j], mask);
            const float *w = W + (long)h * C;
            for (int c = 0; c < C; c++) scores[c] += w[c];
        }
        for (int j = 0; j < d - 1; j++) {
            uint32_t h = hash2(j, xi[j], xi[j + 1], mask);
            const float *w = W + (long)h * C;
            for (int c = 0; c < C; c++) scores[c] += w[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```