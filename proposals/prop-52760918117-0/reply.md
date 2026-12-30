```hypothesis
Label-LocalPolyLinear: expands 64 8x8 pixels to ~338 features (linear, quadratic, and spatially adjacent pairwise products) then fits a multinomial logistic regression with Adam. Local pairwise terms capture stroke/curve structure critical for digits while keeping inference ~5x label-linear cost. Failure: if optimal features need long-range interactions or tuning overfits the 20% split.
```
```python
import json, math, struct, sys

import numpy as np

SEED, LR, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 64, 600000, 100
L2_CANDIDATES = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def build_feature_map(d=64):
    """Return list of feature functions: each maps uint8[64] -> float.
    Features: 64 linear (x_i), 64 quadratic (x_i^2/255), ~210 adjacent pairwise (x_i*x_j/255^2).
    Indices: 0..63 linear, 64..127 quadratic, 128+ pairwise."""
    feat_types = []
    # linear
    for i in range(d):
        feat_types.append(("lin", i))
    # quadratic
    for i in range(d):
        feat_types.append(("quad", i))
    # pairwise: 8x8 grid neighbors (horizontal, vertical, both diagonals)
    for r in range(8):
        for c in range(8):
            i = r * 8 + c
            # right
            if c + 1 < 8:
                j = r * 8 + (c + 1)
                feat_types.append(("pair", i, j))
            # down
            if r + 1 < 8:
                j = (r + 1) * 8 + c
                feat_types.append(("pair", i, j))
            # down-right
            if r + 1 < 8 and c + 1 < 8:
                j = (r + 1) * 8 + (c + 1)
                feat_types.append(("pair", i, j))
            # down-left
            if r + 1 < 8 and c - 1 >= 0:
                j = (r + 1) * 8 + (c - 1)
                feat_types.append(("pair", i, j))
    return feat_types


FEAT_MAP = build_feature_map()
NFEAT = len(FEAT_MAP)  # 64 + 64 + 56+56+49+49 = 338


def extract_features(X):
    """X: (n, 64) uint8 -> (n, NFEAT) float32"""
    n = X.shape[0]
    Z = np.empty((n, NFEAT), dtype=np.float32)
    Xf = X.astype(np.float32)
    col = 0
    # linear: x_i / 16.0 (max pixel value is 16)
    Z[:, col:col+64] = Xf / 16.0
    col += 64
    # quadratic: (x_i / 16.0)^2
    Z[:, col:col+64] = (Xf / 16.0) ** 2
    col += 64
    # pairwise
    for _, i, j in FEAT_MAP[128:]:
        Z[:, col] = (Xf[:, i] / 16.0) * (Xf[:, j] / 16.0)
        col += 1
    assert col == NFEAT
    return Z


def softmax_grad(logits, y):
    """logits (n,C), y (n,) -> grad (n,C)"""
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits, dtype=np.float32)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return probs / len(y)


def train_eval(Z_tr, y_tr, Z_va, y_va, L2, rng, C, max_epochs):
    n, k = Z_tr.shape
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    best_acc, best_W, best_b = -1, None, None
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z, yy = Z_tr[idx], y_tr[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(0)
            t += 1
            # Adam
            beta1, beta2 = 0.9, 0.999
            mW = beta1 * mW + (1 - beta1) * grad_W
            vW = beta2 * vW + (1 - beta2) * grad_W * grad_W
            mb = beta1 * mb + (1 - beta1) * grad_b
            vb = beta2 * vb + (1 - beta2) * grad_b * grad_b
            mW_hat = mW / (1 - beta1 ** t)
            vW_hat = vW / (1 - beta2 ** t)
            mb_hat = mb / (1 - beta1 ** t)
            vb_hat = vb / (1 - beta2 ** t)
            W -= LR * mW_hat / (np.sqrt(vW_hat) + 1e-8)
            b -= LR * mb_hat / (np.sqrt(vb_hat) + 1e-8)
        # validation accuracy
        va_logits = Z_va @ W + b
        va_pred = va_logits.argmax(axis=1)
        acc = (va_pred == y_va).mean()
        if acc > best_acc:
            best_acc, best_W, best_b = acc, W.copy(), b.copy()
    return best_acc, best_W, best_b


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]

    # tuning split: last 20%
    n_tune = n // 5
    idx_all = np.arange(n)
    idx_tr = idx_all[:-n_tune]
    idx_va = idx_all[-n_tune:]

    Z = extract_features(X)
    Z_tr, Z_va = Z[idx_tr], Z[idx_va]
    y_tr, y_va = y[idx_tr], y[idx_va]

    rng = np.random.default_rng(SEED)
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(idx_tr)))

    best_L2, best_acc, best_W, best_b = None, -1, None, None
    for L2 in L2_CANDIDATES:
        acc, W, b = train_eval(Z_tr, y_tr, Z_va, y_va, L2, rng, C, max_epochs)
        if acc > best_acc:
            best_acc, best_L2, best_W, best_b = acc, L2, W, b

    # retrain on all data with best L2
    Z_all = Z
    y_all = y
    max_epochs_full = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    rng2 = np.random.default_rng(SEED)
    _, W_final, b_final = train_eval(Z_all, y_all, Z_all[:1], y_all[:1], best_L2, rng2, C, max_epochs_full)

    # save weights: magic, d, nfeat, C, W[nfeat,C], b[C] (all float32 LE)
    magic = 0x504F4C31  # "POL1"
    out = struct.pack("<4i", magic, card["input"]["bytes"], NFEAT, C)
    out += best_W.astype("<f4").tobytes()
    out += best_b.astype("<f4").tobytes()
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x504F4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], nfeat = hd[2], C = hd[3];
    if (d != 64 || nfeat != 338 || C != 10) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16 + 4L * nfeat * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    const float *W = (const float *)(hd + 4);
    const float *b = W + (long)nfeat * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * nfeat);
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // linear: x_i / 16.0
        for (int j = 0; j < 64; j++) feat[j] = xi[j] / 16.0f;
        // quadratic: (x_i / 16.0)^2
        for (int j = 0; j < 64; j++) { float v = xi[j] / 16.0f; feat[64+j] = v * v; }
        // pairwise (same order as train.py)
        int col = 128;
        for (int r = 0; r < 8; r++) {
            for (int c = 0; c < 8; c++) {
                int idx = r * 8 + c;
                float vi = xi[idx] / 16.0f;
                if (c + 1 < 8) {
                    int jdx = r * 8 + (c + 1);
                    feat[col++] = vi * (xi[jdx] / 16.0f);
                }
                if (r + 1 < 8) {
                    int jdx = (r + 1) * 8 + c;
                    feat[col++] = vi * (xi[jdx] / 16.0f);
                }
                if (r + 1 < 8 && c + 1 < 8) {
                    int jdx = (r + 1) * 8 + (c + 1);
                    feat[col++] = vi * (xi[jdx] / 16.0f);
                }
                if (r + 1 < 8 && c - 1 >= 0) {
                    int jdx = (r + 1) * 8 + (c - 1);
                    feat[col++] = vi * (xi[jdx] / 16.0f);
                }
            }
        }
        // scores = feat @ W + b
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int f = 0; f < nfeat; f++) {
            float v = feat[f];
            const float *wf = W + (long)f * C;
            for (int c = 0; c < C; c++) scores[c] += v * wf[c];
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```