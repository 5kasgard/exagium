```hypothesis
Family: label-fm (factorization machine, degree 2).  
Why: Adult has 14 categorical/ordinal features; pairwise interactions matter but full quadratic is too large. FM uses low-rank latent vectors (k=8) to model interactions compactly, giving richer representation than linear while staying fast (O(d·k) per item).  
Failure signal: dev accuracy ≤ label-linear (0.8524) or inference cost ≥ label-linear.
```

```python
"""Factorization Machine (degree 2) for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights: magic 0x464D4C31, d, k, C; per-class: w0, W[d*256], V[d*256*k] (float32 LE)."""
import json, math, struct, sys

import numpy as np

SEED = 1
BATCH = 64
TUNE_EPOCHS = 10
FULL_EPOCHS = 20

def read_records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(read_records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in read_records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    n_train = int(0.8 * n)
    X_tr, y_tr = X[:n_train], y[:n_train]
    X_va, y_va = X[n_train:], y[n_train:]

    # hyperparameter grid
    k_list = [4, 8, 16]
    lr_list = [0.01, 0.03]
    reg_list = [0.001, 0.01]
    best_acc = -1.0
    best_cfg = None

    for k in k_list:
        for lr in lr_list:
            for reg in reg_list:
                rng = np.random.default_rng(SEED + k * 1000 + int(lr * 10000) + int(reg * 100000))
                w0 = np.zeros(C, np.float32)
                W = np.zeros((C, d, 256), np.float32)
                V = rng.normal(0, 0.01, (C, d, 256, k)).astype(np.float32)
                m_w0 = v_w0 = np.zeros_like(w0)
                m_W = v_W = np.zeros_like(W)
                m_V = v_V = np.zeros_like(V)
                t = 0
                for _ in range(TUNE_EPOCHS):
                    order = rng.permutation(n_train)
                    for s in range(0, n_train, BATCH):
                        idx = order[s:s + BATCH]
                        xb, yb = X_tr[idx], y_tr[idx]
                        bsz = len(yb)
                        scores = np.zeros((bsz, C), np.float32)
                        sum_v = np.zeros((bsz, C, k), np.float32)
                        sum_v2 = np.zeros((bsz, C, k), np.float32)
                        for c in range(C):
                            scores[:, c] = w0[c]
                            for j in range(d):
                                scores[:, c] += W[c, j, xb[:, j]]
                            for j in range(d):
                                v = V[c, j, xb[:, j], :]
                                sum_v[:, c] += v
                                sum_v2[:, c] += v * v
                            for f in range(k):
                                scores[:, c] += 0.5 * (sum_v[:, c, f] ** 2 - sum_v2[:, c, f])
                        # softmax + grad
                        mx = scores.max(axis=1, keepdims=True)
                        exp = np.exp(scores - mx)
                        probs = exp / exp.sum(axis=1, keepdims=True)
                        grad = probs
                        grad[np.arange(bsz), yb] -= 1.0
                        grad /= bsz
                        # gradients
                        gw0 = grad.sum(axis=0)
                        gW = np.zeros_like(W)
                        gV = np.zeros_like(V)
                        for c in range(C):
                            for j in range(d):
                                np.add.at(gW[c, j], xb[:, j], grad[:, c])
                        for c in range(C):
                            for j in range(d):
                                v_ij = V[c, j, xb[:, j], :]
                                factor = sum_v[:, c] - v_ij
                                for f in range(k):
                                    np.add.at(gV[c, j, :, f], xb[:, j], grad[:, c] * factor[:, f])
                        gw0 += reg * w0
                        gW += reg * W
                        gV += reg * V
                        # Adam
                        t += 1
                        b1, b2 = 0.9, 0.999
                        m_w0 = b1 * m_w0 + (1 - b1) * gw0
                        v_w0 = b2 * v_w0 + (1 - b2) * gw0 * gw0
                        w0 -= lr * (m_w0 / (1 - b1 ** t)) / (np.sqrt(v_w0 / (1 - b2 ** t)) + 1e-8)
                        m_W = b1 * m_W + (1 - b1) * gW
                        v_W = b2 * v_W + (1 - b2) * gW * gW
                        W -= lr * (m_W / (1 - b1 ** t)) / (np.sqrt(v_W / (1 - b2 ** t)) + 1e-8)
                        m_V = b1 * m_V + (1 - b1) * gV
                        v_V = b2 * v_V + (1 - b2) * gV * gV
                        V -= lr * (m_V / (1 - b1 ** t)) / (np.sqrt(v_V / (1 - b2 ** t)) + 1e-8)
                # validation accuracy
                scores = np.zeros((len(y_va), C), np.float32)
                sum_v = np.zeros((len(y_va), C, k), np.float32)
                sum_v2 = np.zeros((len(y_va), C, k), np.float32)
                for c in range(C):
                    scores[:, c] = w0[c]
                    for j in range(d):
                        scores[:, c] += W[c, j, X_va[:, j]]
                    for j in range(d):
                        v = V[c, j, X_va[:, j], :]
                        sum_v[:, c] += v
                        sum_v2[:, c] += v * v
                    for f in range(k):
                        scores[:, c] += 0.5 * (sum_v[:, c, f] ** 2 - sum_v2[:, c, f])
                acc = (scores.argmax(axis=1) == y_va).mean()
                if acc > best_acc:
                    best_acc = acc
                    best_cfg = (k, lr, reg)

    # final training on full data
    k, lr, reg = best_cfg
    rng = np.random.default_rng(SEED + 9999)
    w0 = np.zeros(C, np.float32)
    W = np.zeros((C, d, 256), np.float32)
    V = rng.normal(0, 0.01, (C, d, 256, k)).astype(np.float32)
    m_w0 = v_w0 = np.zeros_like(w0)
    m_W = v_W = np.zeros_like(W)
    m_V = v_V = np.zeros_like(V)
    t = 0
    for _ in range(FULL_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)
            scores = np.zeros((bsz, C), np.float32)
            sum_v = np.zeros((bsz, C, k), np.float32)
            sum_v2 = np.zeros((bsz, C, k), np.float32)
            for c in range(C):
                scores[:, c] = w0[c]
                for j in range(d):
                    scores[:, c] += W[c, j, xb[:, j]]
                for j in range(d):
                    v = V[c, j, xb[:, j], :]
                    sum_v[:, c] += v
                    sum_v2[:, c] += v * v
                for f in range(k):
                    scores[:, c] += 0.5 * (sum_v[:, c, f] ** 2 - sum_v2[:, c, f])
            mx = scores.max(axis=1, keepdims=True)
            exp = np.exp(scores - mx)
            probs = exp / exp.sum(axis=1, keepdims=True)
            grad = probs
            grad[np.arange(bsz), yb] -= 1.0
            grad /= bsz
            gw0 = grad.sum(axis=0)
            gW = np.zeros_like(W)
            gV = np.zeros_like(V)
            for c in range(C):
                for j in range(d):
                    np.add.at(gW[c, j], xb[:, j], grad[:, c])
            for c in range(C):
                for j in range(d):
                    v_ij = V[c, j, xb[:, j], :]
                    factor = sum_v[:, c] - v_ij
                    for f in range(k):
                        np.add.at(gV[c, j, :, f], xb[:, j], grad[:, c] * factor[:, f])
            gw0 += reg * w0
            gW += reg * W
            gV += reg * V
            t += 1
            b1, b2 = 0.9, 0.999
            m_w0 = b1 * m_w0 + (1 - b1) * gw0
            v_w0 = b2 * v_w0 + (1 - b2) * gw0 * gw0
            w0 -= lr * (m_w0 / (1 - b1 ** t)) / (np.sqrt(v_w0 / (1 - b2 ** t)) + 1e-8)
            m_W = b1 * m_W + (1 - b1) * gW
            v_W = b2 * v_W + (1 - b2) * gW * gW
            W -= lr * (m_W / (1 - b1 ** t)) / (np.sqrt(v_W / (1 - b2 ** t)) + 1e-8)
            m_V = b1 * m_V + (1 - b1) * gV
            v_V = b2 * v_V + (1 - b2) * gV * gV
            V -= lr * (m_V / (1 - b1 ** t)) / (np.sqrt(v_V / (1 - b2 ** t)) + 1e-8)

    # write weights
    magic = 0x464D4C31  # FML1
    hdr = struct.pack("<4i", magic, d, k, C)
    out = bytearray(hdr)
    for c in range(C):
        out += w0[c].astype("<f4").tobytes()
        out += W[c].ravel().astype("<f4").tobytes()
        out += V[c].ravel().astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks.
 * ./infer weights.bin in.rec N
 * Each input record: d bytes (feature values 0..255).
 * Output: one byte per record (class index). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static unsigned char *slurp(const char *path, long *len) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(3); }
    fseek(f, 0, SEEK_END);
    *len = ftell(f);
    fseek(f, 0, SEEK_SET);
    unsigned char *buf = malloc(*len ? *len : 1);
    if (fread(buf, 1, *len, f) != (size_t)*len) { fprintf(stderr, "short read %s\n", path); exit(3); }
    fclose(f);
    return buf;
}

static const unsigned char *next_rec(const unsigned char *buf, long n, long *pos, uint32_t *out_len) {
    if (*pos + 4 > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    uint32_t k = (uint32_t)buf[*pos] | (uint32_t)buf[*pos+1]<<8 | (uint32_t)buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *out_len = k;
    const unsigned char *rec = buf + *pos + 4;
    *pos += 4 + k;
    return rec;
}

static void put_rec(FILE *f, unsigned char byte) {
    unsigned char hdr[4] = {1, 0, 0, 0};
    fwrite(hdr, 1, 4, f);
    fwrite(&byte, 1, 1, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C < 1 || C > 256 || k < 1 || k > 32 || d < 1 || d > 256) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected_floats = (long)C * (1L + (long)d * 256 * (1L + k));
    if (nw != 16 + 4 * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *data = (const float *)(hd + 4);
    const float *w0 = data; data += C;
    const float **W = malloc(C * sizeof(float*));
    const float **V = malloc(C * sizeof(float*));
    for (int c = 0; c < C; c++) {
        W[c] = data; data += d * 256;
        V[c] = data; data += (long)d * 256 * k;
    }

    long N = atol(argv[3]);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    long pos = 0;

    for (long i = 0; i < N; i++) {
        uint32_t rec_len;
        const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld has %u bytes, expected %d\n", i, rec_len, d); return 3; }

        float best_score = -1e30f;
        int best_class = 0;
        for (int c = 0; c < C; c++) {
            float score = w0[c];
            float sum_v[32] = {0};
            float sum_v2[32] = {0};
            for (int j = 0; j < d; j++) {
                int idx = j * 256 + xi[j];
                score += W[c][idx];
                const float *v_ptr = V[c] + (long)idx * k;
                for (int f = 0; f < k; f++) {
                    float v = v_ptr[f];
                    sum_v[f] += v;
                    sum_v2[f] += v * v;
                }
            }
            for (int f = 0; f < k; f++)
                score += 0.5f * (sum_v[f] * sum_v[f] - sum_v2[f]);
            if (c == 0 || score > best_score) {
                best_score = score;
                best_class = c;
            }
        }
        put_rec(stdout, (unsigned char)best_class);
    }
    return 0;
}
```