```hypothesis
Family: label-hashed-cross (logistic regression with hashed pairwise feature crosses).
Why: The Adult dataset has strong feature interactions (e.g., education × occupation, marital-status × relationship) that a linear model misses. Adding all 91 pairwise crosses via a fixed-size hash table (64K entries) captures non-linearities with minimal inference overhead (~200 ns/item vs 60 ns for linear) and no external dependencies.
Failure signal: Dev accuracy ≤ 0.8524 (label-linear) or inference > 500 ns/item.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
K_CANDIDATES = [16384, 32768, 65536, 131072]

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def hash_idx(pair_idx, v1, v2, K):
    h = (pair_idx << 16) | (v1 << 8) | v2
    h ^= h >> 16
    h = (h * 0x85ebca6b) & 0xFFFFFFFF
    h ^= h >> 13
    h = (h * 0xc2b2ae35) & 0xFFFFFFFF
    h ^= h >> 16
    return h & (K - 1)

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = records(sys.argv[2])
    y_bytes = records(sys.argv[3])
    X = np.frombuffer(b"".join(X_bytes), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in y_bytes], dtype=np.int64)
    n, d = X.shape
    C = card["classes"]
    rng = np.random.default_rng(SEED)
    pairs = [(j1, j2) for j1 in range(d) for j2 in range(j1 + 1, d)]
    n_pairs = len(pairs)
    val_start = int(n * 0.8)
    X_train, X_val = X[:val_start], X[val_start:]
    y_train, y_val = y[:val_start], y[val_start:]
    n_train = len(X_train)
    best_K = K_CANDIDATES[0]
    best_val_acc = -1.0
    best_T_lin = best_b_lin = best_Cross = None
    for K in K_CANDIDATES:
        T_lin = (rng.uniform(-1, 1, (d, 256, C)) * 0.01).astype(np.float32)
        b_lin = np.zeros(C, np.float32)
        Cross = (rng.uniform(-1, 1, (K, C)) * 0.01).astype(np.float32)
        m_T, v_T = np.zeros_like(T_lin), np.zeros_like(T_lin)
        m_b, v_b = np.zeros_like(b_lin), np.zeros_like(b_lin)
        m_C, v_C = np.zeros_like(Cross), np.zeros_like(Cross)
        t = 0
        epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_train))
        for _ in range(epochs):
            order = rng.permutation(n_train)
            for s in range(0, n_train, BATCH):
                idx = order[s:s + BATCH]
                xb, yb = X_train[idx], y_train[idx]
                bs = len(yb)
                scores = np.zeros((bs, C), np.float32)
                for j in range(d):
                    scores += T_lin[j, xb[:, j]]
                scores += b_lin
                for p_idx, (j1, j2) in enumerate(pairs):
                    v1 = xb[:, j1]; v2 = xb[:, j2]
                    h = np.array([hash_idx(p_idx, v1[i], v2[i], K) for i in range(bs)], dtype=np.int32)
                    scores += Cross[h]
                scores -= scores.max(axis=1, keepdims=True)
                exp_scores = np.exp(scores)
                probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
                probs[np.arange(bs), yb] -= 1.0
                grad = probs / bs
                for j in range(d):
                    np.add.at(T_lin[j], xb[:, j], grad)
                b_lin += grad.sum(axis=0)
                for p_idx, (j1, j2) in enumerate(pairs):
                    v1 = xb[:, j1]; v2 = xb[:, j2]
                    h = np.array([hash_idx(p_idx, v1[i], v2[i], K) for i in range(bs)], dtype=np.int32)
                    np.add.at(Cross, h, grad)
                t += 1
                for param, grad, m, v in [
                    (T_lin, T_lin * L2, m_T, v_T),
                    (b_lin, np.zeros_like(b_lin), m_b, v_b),
                    (Cross, Cross * L2, m_C, v_C),
                ]:
                    m *= 0.9; m += 0.1 * grad
                    v *= 0.999; v += 0.001 * grad * grad
                    m_hat = m / (1 - 0.9 ** t)
                    v_hat = v / (1 - 0.999 ** t)
                    param -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        val_scores = np.zeros((len(X_val), C), np.float32)
        for j in range(d):
            val_scores += T_lin[j, X_val[:, j]]
        val_scores += b_lin
        for p_idx, (j1, j2) in enumerate(pairs):
            v1 = X_val[:, j1]; v2 = X_val[:, j2]
            h = np.array([hash_idx(p_idx, v1[i], v2[i], K) for i in range(len(X_val))], dtype=np.int32)
            val_scores += Cross[h]
        val_acc = (val_scores.argmax(axis=1) == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_K = K
            best_T_lin, best_b_lin, best_Cross = T_lin.copy(), b_lin.copy(), Cross.copy()
    K = best_K
    T_lin = (rng.uniform(-1, 1, (d, 256, C)) * 0.01).astype(np.float32)
    b_lin = np.zeros(C, np.float32)
    Cross = (rng.uniform(-1, 1, (K, C)) * 0.01).astype(np.float32)
    m_T, v_T = np.zeros_like(T_lin), np.zeros_like(T_lin)
    m_b, v_b = np.zeros_like(b_lin), np.zeros_like(b_lin)
    m_C, v_C = np.zeros_like(Cross), np.zeros_like(Cross)
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bs = len(yb)
            scores = np.zeros((bs, C), np.float32)
            for j in range(d):
                scores += T_lin[j, xb[:, j]]
            scores += b_lin
            for p_idx, (j1, j2) in enumerate(pairs):
                v1 = xb[:, j1]; v2 = xb[:, j2]
                h = np.array([hash_idx(p_idx, v1[i], v2[i], K) for i in range(bs)], dtype=np.int32)
                scores += Cross[h]
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(bs), yb] -= 1.0
            grad = probs / bs
            for j in range(d):
                np.add.at(T_lin[j], xb[:, j], grad)
            b_lin += grad.sum(axis=0)
            for p_idx, (j1, j2) in enumerate(pairs):
                v1 = xb[:, j1]; v2 = xb[:, j2]
                h = np.array([hash_idx(p_idx, v1[i], v2[i], K) for i in range(bs)], dtype=np.int32)
                np.add.at(Cross, h, grad)
            t += 1
            for param, grad, m, v in [
                (T_lin, T_lin * L2, m_T, v_T),
                (b_lin, np.zeros_like(b_lin), m_b, v_b),
                (Cross, Cross * L2, m_C, v_C),
            ]:
                m *= 0.9; m += 0.1 * grad
                v *= 0.999; v += 0.001 * grad * grad
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    out = struct.pack("<4i", 0x48435253, d, K, C)
    out += T_lin.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()
    out += Cross.astype("<f4").tobytes()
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

static inline uint32_t hash_pair(uint32_t pair_idx, uint32_t v1, uint32_t v2, uint32_t K_mask) {
    uint32_t h = (pair_idx << 16) | (v1 << 8) | v2;
    h ^= h >> 16;
    h *= 0x85ebca6b;
    h ^= h >> 13;
    h *= 0xc2b2ae35;
    h ^= h >> 16;
    return h & K_mask;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x48435253) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d != 14) { fprintf(stderr, "bad weights params\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * C + C + (long)K * C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *T_lin = (const float *)(hd + 4);
    const float *b_lin = T_lin + (long)d * 256 * C;
    const float *Cross = b_lin + C;
    int pairs[91][2];
    int p_idx = 0;
    for (int j1 = 0; j1 < d; j1++)
        for (int j2 = j1 + 1; j2 < d; j2++) {
            pairs[p_idx][0] = j1;
            pairs[p_idx][1] = j2;
            p_idx++;
        }
    int n_pairs = p_idx;
    uint32_t K_mask = K - 1;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float scores[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        scores[0] = b_lin[0]; scores[1] = b_lin[1];
        for (int j = 0; j < d; j++) {
            const float *t = T_lin + ((long)j * 256 + xi[j]) * C;
            scores[0] += t[0]; scores[1] += t[1];
        }
        for (int p = 0; p < n_pairs; p++) {
            uint32_t v1 = xi[pairs[p][0]], v2 = xi[pairs[p][1]];
            uint32_t idx = hash_pair(p, v1, v2, K_mask);
            const float *cw = Cross + (long)idx * C;
            scores[0] += cw[0]; scores[1] += cw[1];
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```