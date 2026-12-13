```hypothesis
Factorization Machine (label-fm) with per-(column,value) embeddings captures pairwise feature interactions (e.g., education×occupation) critical for tabular data. It adds only O(d²k) inference work (d=14, k=8 → ~1.5K ops) vs linear's O(d), while being far cheaper than MLP/GBDT. Tuning k on the last 20% of train.in should beat label-linear's 0.8524 and approach label-mlp16's 0.8591 at lower CPU cost. Failure: if interactions are negligible or require higher-order terms, extra params hurt without accuracy gain.
```
```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 600000, 50
CANDIDATE_K = [4, 8, 16, 32]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def train_fm(X, y, d, k, epochs, rng):
    n = X.shape[0]
    W = np.zeros((d, 256), np.float32)
    V = (rng.normal(0, 0.01, (d, 256, k))).astype(np.float32)
    b = np.float32(0.0)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mV, vV = np.zeros_like(V), np.zeros_like(V)
    mb, vb = np.float32(0.0), np.float32(0.0)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]
            yb = y[idx]
            B = len(xb)
            emb = np.stack([V[j, xb[:, j]] for j in range(d)], axis=1)
            linear = b + np.sum(W[np.arange(d), xb.T], axis=0)
            inter = np.zeros(B, np.float32)
            for i in range(d):
                for j in range(i+1, d):
                    inter += np.sum(emb[:, i] * emb[:, j], axis=1)
            score = linear + inter
            p = 1.0 / (1.0 + np.exp(-score))
            grad = (p - yb).astype(np.float32)
            gb = np.sum(grad)
            gW = np.zeros_like(W)
            for j in range(d):
                np.add.at(gW[j], xb[:, j], grad)
            gV = np.zeros_like(V)
            for i in range(d):
                sum_other = np.sum(emb[:, :i], axis=1) + np.sum(emb[:, i+1:], axis=1)
                for f in range(k):
                    np.add.at(gV[i, :, f], xb[:, i], grad * sum_other[:, f])
            gW += L2 * W
            gV += L2 * V
            gb += L2 * b
            t += 1
            mW = beta1 * mW + (1 - beta1) * gW
            vW = beta2 * vW + (1 - beta2) * gW * gW
            W -= LR * (mW / (1 - beta1**t)) / (np.sqrt(vW / (1 - beta2**t)) + eps)
            mV = beta1 * mV + (1 - beta1) * gV
            vV = beta2 * vV + (1 - beta2) * gV * gV
            V -= LR * (mV / (1 - beta1**t)) / (np.sqrt(vV / (1 - beta2**t)) + eps)
            mb = beta1 * mb + (1 - beta1) * gb
            vb = beta2 * vb + (1 - beta2) * gb * gb
            b -= LR * (mb / (1 - beta1**t)) / (np.sqrt(vb / (1 - beta2**t)) + eps)
    return W, V, b

def evaluate_fm(X, y, W, V, b):
    n, d = X.shape
    emb = np.stack([V[j, X[:, j]] for j in range(d)], axis=1)
    linear = b + np.sum(W[np.arange(d), X.T], axis=0)
    inter = np.zeros(n, np.float32)
    for i in range(d):
        for j in range(i+1, d):
            inter += np.sum(emb[:, i] * emb[:, j], axis=1)
    score = linear + inter
    pred = (score > 0).astype(np.int64)
    return np.mean(pred == y)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    assert card["classes"] == 2
    n = X.shape[0]
    split = int(n * 0.8)
    X_tr, X_te = X[:split], X[split:]
    y_tr, y_te = y[:split], y[split:]
    best_k, best_acc = 8, -1.0
    for k in CANDIDATE_K:
        rng = np.random.default_rng(SEED)
        epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / split))
        W, V, b = train_fm(X_tr, y_tr, d, k, epochs, rng)
        acc = evaluate_fm(X_te, y_te, W, V, b)
        if acc > best_acc:
            best_acc, best_k = acc, k
    rng = np.random.default_rng(SEED)
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    W, V, b = train_fm(X, y, d, best_k, epochs, rng)
    out = struct.pack("<4i", 0x464D4C31, d, best_k, 2)
    out += W.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    out += struct.pack("<f", b)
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || k < 1 || k > 64 || d != 14) { fprintf(stderr, "bad weights params\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 + (long)d * 256 * k + 1);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    const float *W = (const float *)(hd + 4);
    const float *V = W + d * 256;
    const float *b = V + d * 256 * k;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long idx = 0; idx < N; idx++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", idx, len, d); return 3; }
        float score = b[0];
        for (int j = 0; j < d; j++) score += W[j * 256 + xi[j]];
        for (int i1 = 0; i1 < d; i1++) {
            const float *vi = V + ((long)i1 * 256 + xi[i1]) * k;
            for (int i2 = i1 + 1; i2 < d; i2++) {
                const float *vj = V + ((long)i2 * 256 + xi[i2]) * k;
                for (int f = 0; f < k; f++) score += vi[f] * vj[f];
            }
        }
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```