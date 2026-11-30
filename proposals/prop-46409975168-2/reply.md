```hypothesis
Family: label-hashngram. Hashes all n-grams (lengths 1–3) from the 16-byte context into a fixed table (M=8192) with a linear output layer; captures local character interactions like an n-gram model but with constant memory and fast inference. Hyperparameters chosen on the last 20% of train. If dev accuracy ≤ 0.34 or Ir/item > 8000, the approach fails.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
MAX_NGRAM_LEN = 3
FNV_OFFSET = 2166136261
FNV_PRIME = 16777619
MAGIC = 0x484E474C  # "LNGH"

def fnv1a(arr, length):
    h = FNV_OFFSET
    h ^= length
    h = (h * FNV_PRIME) & 0xFFFFFFFF
    for b in arr:
        h ^= b
        h = (h * FNV_PRIME) & 0xFFFFFFFF
    return h

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def ngram_indices(context, M):
    idx = []
    for L in range(1, MAX_NGRAM_LEN+1):
        for i in range(0, 17 - L):
            h = fnv1a(context[i:i+L], L)
            idx.append(h & (M-1))
    return np.array(idx, dtype=np.uint32)

def evaluate(W, bias, X_indices, y, C):
    correct = 0
    for inds, target in zip(X_indices, y):
        logits = bias + W[inds].sum(axis=0)
        if np.argmax(logits) == target:
            correct += 1
    return correct / len(y)

def train_full(X, y, M, C, lr, l2, batch_size, epochs, seed):
    rng = np.random.default_rng(seed)
    indices_list = [ngram_indices(x, M) for x in X]
    W = np.zeros((M, C), dtype=np.float32)
    bias = np.zeros(C, dtype=np.float32)
    m_W = np.zeros_like(W); v_W = np.zeros_like(W)
    m_b = np.zeros_like(bias); v_b = np.zeros_like(bias)
    t = 0
    n = len(X)
    for _ in range(epochs):
        order = rng.permutation(n)
        for start in range(0, n, batch_size):
            batch_idx = order[start:start+batch_size]
            bs = len(batch_idx)
            grad_W = np.zeros((M, C), dtype=np.float32)
            grad_b = np.zeros(C, dtype=np.float32)
            for idx in batch_idx:
                inds = indices_list[idx]
                logits = bias + W[inds].sum(axis=0)
                logits -= logits.max()
                exp_logits = np.exp(logits)
                probs = exp_logits / exp_logits.sum()
                dlogits = probs
                dlogits[y[idx]] -= 1.0
                grad_b += dlogits
                np.add.at(grad_W, inds, dlogits)
            grad_W /= bs
            grad_b /= bs
            grad_W += l2 * W
            t += 1
            m_W = 0.9 * m_W + 0.1 * grad_W
            v_W = 0.999 * v_W + 0.001 * grad_W * grad_W
            m_hat = m_W / (1 - 0.9**t)
            v_hat = v_W / (1 - 0.999**t)
            W -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
            m_b = 0.9 * m_b + 0.1 * grad_b
            v_b = 0.999 * v_b + 0.001 * grad_b * grad_b
            m_hat_b = m_b / (1 - 0.9**t)
            v_hat_b = v_b / (1 - 0.999**t)
            bias -= lr * m_hat_b / (np.sqrt(v_hat_b) + 1e-8)
    return W, bias

def main():
    card = json.load(open(sys.argv[1]))
    train_in, train_key, weights_out = sys.argv[2], sys.argv[3], sys.argv[4]
    d = card["input"]["bytes"]
    C = card["classes"]
    X_all = np.frombuffer(b"".join(records(train_in)), dtype=np.uint8).reshape(-1, d)
    y_all = np.array([r[0] for r in records(train_key)], dtype=np.int64)
    n = len(X_all)
    split = int(0.8 * n)
    X_train, y_train = X_all[:split], y_all[:split]
    X_tune, y_tune = X_all[split:], y_all[split:]

    configs = [
        {"M": 4096, "lr": 0.03, "l2": 1e-4, "batch": 64, "epochs": 10},
        {"M": 4096, "lr": 0.1,  "l2": 1e-4, "batch": 64, "epochs": 10},
        {"M": 8192, "lr": 0.03, "l2": 1e-4, "batch": 64, "epochs": 10},
        {"M": 8192, "lr": 0.1,  "l2": 1e-4, "batch": 64, "epochs": 10},
    ]
    best_acc = -1.0
    best_cfg = None
    for i, cfg in enumerate(configs):
        W, bias = train_full(X_train, y_train, cfg["M"], C, cfg["lr"], cfg["l2"], cfg["batch"], cfg["epochs"], SEED + i)
        tune_idx = [ngram_indices(x, cfg["M"]) for x in X_tune]
        acc = evaluate(W, bias, tune_idx, y_tune, C)
        print(f"Config {cfg}: tune acc={acc:.4f}")
        if acc > best_acc:
            best_acc = acc
            best_cfg = cfg

    print(f"Best config: {best_cfg}, acc={best_acc:.4f}")
    final_W, final_bias = train_full(X_all, y_all, best_cfg["M"], C, best_cfg["lr"], best_cfg["l2"], best_cfg["batch"], 20, SEED)

    header = struct.pack("<5i", MAGIC, best_cfg["M"], C, MAX_NGRAM_LEN, 0)
    with open(weights_out, "wb") as f:
        f.write(header)
        f.write(final_W.astype("<f4").tobytes())
        f.write(final_bias.astype("<f4").tobytes())

if __name__ == "__main__":
    main()
```

```c
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static unsigned char *slurp(const char *path, long *len) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(3); }
    fseek(f, 0, SEEK_END); *len = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *buf = malloc(*len ? *len : 1);
    if (fread(buf, 1, *len, f) != (size_t)*len) { fprintf(stderr, "short read %s\n", path); exit(3); }
    fclose(f);
    return buf;
}

static const unsigned char *next_rec(const unsigned char *buf, long n, long *pos, uint32_t *out_len) {
    if (*pos + 4 > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *out_len = k;
    const unsigned char *rec = buf + *pos + 4;
    *pos += 4 + k;
    return rec;
}

static void put_rec(FILE *f, const unsigned char *rec, uint32_t len) {
    unsigned char hdr[4] = {len & 255, len>>8 & 255, len>>16 & 255, len>>24};
    fwrite(hdr, 1, 4, f); fwrite(rec, 1, len, f);
}

static uint32_t fnv1a(const unsigned char *data, int len) {
    uint32_t h = 2166136261u;
    h ^= (uint32_t)len;
    h *= 16777619u;
    for (int i = 0; i < len; i++) {
        h ^= data[i];
        h *= 16777619u;
    }
    return h;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long wlen, ilen = 0;
    int32_t *hdr = (int32_t *)slurp(argv[1], &wlen);
    if (wlen < 20 || hdr[0] != 0x484E474C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int M = hdr[1], C = hdr[2], max_ngram = hdr[3];
    if (C < 1 || C > 256 || max_ngram != 3) { fprintf(stderr, "bad weights header\n"); return 3; }
    size_t expected = 20 + (size_t)M * C * 4 + (size_t)C * 4;
    if (wlen != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W = (const float *)(hdr + 5);
    const float *bias = W + (size_t)M * C;

    unsigned char *ibuf = NULL;
    if (atol(argv[3]) > 0) ibuf = slurp(argv[2], &ilen);
    long N = atol(argv[3]), ipos = 0;

    float *logits = malloc(C * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t reclen; const unsigned char *rec = next_rec(ibuf, ilen, &ipos, &reclen);
        if (reclen != 16) { fprintf(stderr, "record %ld is %u bytes, not 16\n", i, reclen); return 3; }
        for (int c = 0; c < C; c++) logits[c] = bias[c];
        for (int L = 1; L <= 3; L++) {
            for (int p = 0; p <= 16 - L; p++) {
                uint32_t h = fnv1a(rec + p, L);
                size_t idx = (h & (M - 1)) * (size_t)C;
                for (int c = 0; c < C; c++) logits[c] += W[idx + c];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```