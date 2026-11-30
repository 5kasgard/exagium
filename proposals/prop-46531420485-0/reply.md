```hypothesis
Family: label-emb-mlp (embedding + tiny MLP). Categorical features get dense embeddings instead of one-hot; ordinal features also get small embeddings. A single ReLU hidden layer (H=8) on top of concatenated embeddings (E=2 per feature) adds non-linearity with only ~7k parameters. Expect dev accuracy ≥0.855 (beating label-linear's 0.8524) at ~1000 Ir/item (between label-linear 719 and label-mlp16 2325). Failure: accuracy ≤0.852 or Ir/item ≥2000.
```
```python
"""label-emb-mlp: embeddings per feature value + one ReLU hidden layer.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# hyper-parameters to tune on the last 20% of train.in
E_CHOICES = [2, 4]
H_CHOICES = [4, 8, 16]
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def split_train_tune(X, y, tune_frac=0.2):
    n = X.shape[0]
    tune_n = int(n * tune_frac)
    return X[:-tune_n], y[:-tune_n], X[-tune_n:], y[-tune_n:]


def accuracy(logits, y):
    return (logits.argmax(1) == y).mean()


def forward(Emb, W1, b1, W2, b2, X_idx):
    # X_idx: (n, d) uint8
    n, d = X_idx.shape
    E = Emb.shape[2]
    # concatenate embeddings
    cat = Emb[X_idx, np.arange(d)].reshape(n, d * E)  # (n, d*E)
    h = np.maximum(cat @ W1 + b1, 0)
    return h @ W2 + b2


def train_one(X_tr, y_tr, X_va, y_va, d, C, E, H, rng):
    n_tr = X_tr.shape[0]
    # init embeddings: (d, 256, E)
    Emb = rng.normal(0, 0.01, (d, 256, E)).astype(np.float32)
    W1 = rng.normal(0, math.sqrt(2.0 / (d * E)), (d * E, H)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = rng.normal(0, math.sqrt(2.0 / H), (H, C)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [Emb, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_tr))
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_tr[idx], y_tr[idx]
            n_b = len(yb)

            # forward
            cat = Emb[xb, np.arange(d)].reshape(n_b, d * E)
            pre = cat @ W1 + b1
            h = np.maximum(pre, 0)
            logits = h @ W2 + b2

            # softmax + cross-entropy gradient
            logits -= logits.max(1, keepdims=True)
            exp = np.exp(logits)
            probs = exp / exp.sum(1, keepdims=True)
            probs[np.arange(n_b), yb] -= 1.0
            probs /= n_b

            # backward
            gW2 = h.T @ probs + L2 * W2
            gb2 = probs.sum(0)
            gh = probs @ W2.T
            gh[pre <= 0] = 0
            gW1 = cat.T @ gh + L2 * W1
            gb1 = gh.sum(0)
            gcat = gh @ W1.T
            gEmb = np.zeros_like(Emb)
            np.add.at(gEmb, (xb, np.arange(d)), gcat.reshape(n_b, d, E))

            grads = [gEmb, gW1, gb1, gW2, gb2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # validation accuracy
    va_logits = forward(Emb, W1, b1, W2, b2, X_va)
    return accuracy(va_logits, y_va), params


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]

    X_tr, y_tr, X_va, y_va = split_train_tune(X, y)

    rng = np.random.default_rng(SEED)
    best_acc, best_cfg, best_params = -1, None, None
    for E in E_CHOICES:
        for H in H_CHOICES:
            rng_cfg = np.random.default_rng(SEED + E * 100 + H)
            acc, params = train_one(X_tr, y_tr, X_va, y_va, d, C, E, H, rng_cfg)
            if acc > best_acc:
                best_acc, best_cfg, best_params = acc, (E, H), params

    # retrain on all data with best config
    E, H = best_cfg
    rng_final = np.random.default_rng(SEED + 999)
    _, best_params = train_one(X, y, X[:1], y[:1], d, C, E, H, rng_final)  # dummy val
    Emb, W1, b1, W2, b2 = best_params

    # write weights.bin
    # header: magic, d, H, C, E
    magic = 0x454D424C  # 'L','B','M','E' little-endian
    hdr = struct.pack("<5i", magic, d, H, C, E)
    # embeddings: d * 256 * E floats
    emb_bytes = Emb.astype("<f4").tobytes()
    # MLP weights
    mlp_bytes = (W1.astype("<f4").tobytes() +
                 b1.astype("<f4").tobytes() +
                 W2.astype("<f4").tobytes() +
                 b2.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(hdr + emb_bytes + mlp_bytes)


if __name__ == "__main__":
    main()
```
```c
/* label-emb-mlp inference: ./infer weights.bin in.rec N
 * Input record: d bytes (feature values 0..255). Output: 1 byte class index. */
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
    int d = hd[1], H = hd[2], C = hd[3], E = hd[4];
    if (C < 1 || C > 256 || H < 0 || E < 1 || E > 8) { fprintf(stderr, "bad header values\n"); return 3; }
    int dE = d * E;
    long expected = 20L + 4L * ((long)d * 256 * E + (long)dE * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *Emb = (const float *)(hd + 5);
    const float *W1 = Emb + (long)d * 256 * E;
    const float *b1 = W1 + (long)dE * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *cat = malloc(sizeof(float) * dE);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // concatenate embeddings
        for (int j = 0; j < d; j++) {
            const float *e = Emb + ((long)j * 256 + xi[j]) * E;
            memcpy(cat + j * E, e, sizeof(float) * E);
        }

        // hidden layer: ReLU(cat * W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int k = 0; k < dE; k++) sum += cat[k] * W1[(long)k * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // output layer
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```