```hypothesis
The label-dct family applies a fixed DCT-II front-end to each 64-sample window, keeping the first K coefficients, followed by a linear classifier trained with Adam. Because the normal signal is a noisy sinusoid, its energy concentrates in few low-frequency DCT bins; injected anomalies (spike, level shift, frequency change) perturb the spectrum in distinctive ways (broadband, DC, bin shift) that a linear model on raw bytes cannot capture as efficiently. If dev accuracy does not beat label-linear, the frequency-domain assumption is invalid for this quantization/noise level.
```

```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dct_matrix(K, N):
    n = np.arange(N, dtype=np.float64)
    k = np.arange(K, dtype=np.float64).reshape(-1, 1)
    return np.cos(np.pi / N * (n + 0.5) * k).astype(np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X_bytes.shape
    assert d == 64

    # validation split: last 20%
    val_size = n // 5
    train_size = n - val_size
    X_train, X_val = X_bytes[:train_size], X_bytes[train_size:]
    y_train, y_val = y[:train_size], y[train_size:]

    best_acc = -1.0
    best_K = 16
    best_W = None
    best_b = None
    best_cos = None

    for K in [8, 16, 32]:
        cos = dct_matrix(K, d)
        Z_train = X_train.astype(np.float32) @ cos.T
        Z_val = X_val.astype(np.float32) @ cos.T

        rng = np.random.default_rng(SEED)
        W = (rng.uniform(-1, 1, (K, C)) * math.sqrt(6.0 / K)).astype(np.float32)
        b = np.zeros(C, np.float32)
        params = [W, b]
        state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
        t = 0

        max_epochs_search = min(MAX_EPOCHS, math.ceil(SAMPLES / train_size))
        for _ in range(max_epochs_search):
            order = rng.permutation(train_size)
            for s in range(0, train_size, BATCH):
                idx = order[s:s + BATCH]
                z, yy = Z_train[idx], y_train[idx]
                logits = z @ W + b
                logits -= logits.max(axis=1, keepdims=True)
                exp_logits = np.exp(logits)
                probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
                probs[np.arange(len(yy)), yy] -= 1.0
                grad = probs / len(yy)
                grad_W = z.T @ grad + L2 * W
                grad_b = grad.sum(axis=0)
                grads = [grad_W, grad_b]
                t += 1
                for i, (p, gr) in enumerate(zip(params, grads)):
                    m, v = state[i]
                    m *= 0.9; m += 0.1 * gr
                    v *= 0.999; v += 0.001 * gr * gr
                    p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

        logits_val = Z_val @ W + b
        preds = logits_val.argmax(axis=1)
        acc = (preds == y_val).mean()
        if acc > best_acc:
            best_acc = acc
            best_K = K
            best_W = W.copy()
            best_b = b.copy()
            best_cos = cos.copy()

    # retrain on full data with best_K
    cos = best_cos
    Z_full = X_bytes.astype(np.float32) @ cos.T
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (best_K, C)) * math.sqrt(6.0 / best_K)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_full[idx], y[idx]
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = probs / len(yy)
            grad_W = z.T @ grad + L2 * W
            grad_b = grad.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    magic = 0x44435431  # "DCT1"
    out = struct.pack("<3i", magic, best_K, C)
    out += cos.astype("<f4").tobytes()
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f);
    fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hdr = (int32_t*)wb;
    uint32_t magic = hdr[0];
    int K = hdr[1];
    int C = hdr[2];
    if (magic != 0x44435431) { fprintf(stderr, "bad magic\n"); return 3; }
    if (K <= 0 || K > 64 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 12 + (long)K * 64 * 4 + (long)K * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *cos = (const float*)(wb + 12);
    const float *W = cos + (long)K * 64;
    const float *b = W + (long)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *dct = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        for (int kk = 0; kk < K; kk++) {
            float sum = 0.0f;
            for (int n = 0; n < 64; n++) {
                sum += xi[n] * cos[kk*64 + n];
            }
            dct[kk] = sum;
        }
        for (int c = 0; c < C; c++) {
            scores[c] = b[c];
            for (int kk = 0; kk < K; kk++) {
                scores[c] += dct[kk] * W[kk*C + c];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```