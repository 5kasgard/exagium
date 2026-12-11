```hypothesis
Family: label-embedding. Learned per-feature embeddings (256 x E) for all 14 columns (ordinal and categorical) followed by one ReLU hidden layer (size H) and a 2-class output. Embeddings capture non-linear feature interactions more efficiently than one-hot linear models, and the single hidden layer adds modest non-linearity. The adult dataset has many categorical features with high cardinality; embeddings should group similar categories and outperform label-linear (0.8524) on dev, approaching label-gbdt (0.8664), while inference cost stays well below label-gbdt. If dev accuracy does not exceed label-linear or inference cost per item exceeds label-linear without accuracy gain, the hypothesis fails.
```

```python
import json, math, struct, sys

import numpy as np

# hyperparameter grid for tuning split
E_GRID = [4, 8, 16]
H_GRID = [16, 32, 64]
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def accuracy(y_true, y_pred):
    return (y_true == y_pred).mean()


def train_eval(X_tr, y_tr, X_val, y_val, d, E, H, C, epochs, rng):
    # parameters
    emb = (rng.uniform(-1, 1, (d, 256, E)) * math.sqrt(6.0 / E)).astype(np.float32)
    W1 = (rng.uniform(-1, 1, (d * E, H)) * math.sqrt(6.0 / (d * E))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [emb, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n_tr = X_tr.shape[0]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s + BATCH]
            xb = X_tr[idx]
            yb = y_tr[idx]
            bs = len(yb)

            # forward
            # embeddings: (bs, d, E)
            emb_batch = emb[np.arange(d)[None, :], xb[:, :, None], np.arange(E)[None, None, :]]  # (bs, d, E)
            x = emb_batch.reshape(bs, d * E)  # (bs, d*E)
            h_pre = x @ W1 + b1
            h = np.maximum(h_pre, 0)
            logits = h @ W2 + b2

            # loss gradient (softmax cross-entropy)
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bs), yb] -= 1.0
            grad_logits = probs / bs

            # backward
            grad_W2 = h.T @ grad_logits
            grad_b2 = grad_logits.sum(axis=0)
            grad_h = grad_logits @ W2.T
            grad_h_pre = grad_h * (h_pre > 0)
            grad_W1 = x.T @ grad_h_pre
            grad_b1 = grad_h_pre.sum(axis=0)
            grad_x = grad_h_pre @ W1.T  # (bs, d*E)
            grad_emb = np.zeros_like(emb)
            # scatter-add gradients to embeddings
            grad_emb_flat = grad_x.reshape(bs, d, E)
            np.add.at(grad_emb, (np.arange(d)[None, :, None], xb[:, :, None], np.arange(E)[None, None, :]), grad_emb_flat)

            # L2 regularization
            grad_W1 += L2 * W1
            grad_W2 += L2 * W2
            grad_emb += L2 * emb

            grads = [grad_emb, grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # validation accuracy
    emb_val = emb[np.arange(d)[None, :], X_val[:, :, None], np.arange(E)[None, None, :]]
    x_val = emb_val.reshape(X_val.shape[0], d * E)
    h_val = np.maximum(x_val @ W1 + b1, 0)
    logits_val = h_val @ W2 + b2
    preds = logits_val.argmax(axis=1)
    return accuracy(y_val, preds), params


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]

    # tuning split: last 20%
    val_size = n // 5
    tr_idx = np.arange(n - val_size)
    val_idx = np.arange(n - val_size, n)
    X_tr, y_tr = X[tr_idx], y[tr_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(tr_idx)))
    rng = np.random.default_rng(SEED)

    best_acc = -1
    best_params = None
    best_E = best_H = None

    for E in E_GRID:
        for H in H_GRID:
            # deterministic per config
            cfg_rng = np.random.default_rng(SEED + E * 100 + H)
            acc, params = train_eval(X_tr, y_tr, X_val, y_val, d, E, H, C, epochs, cfg_rng)
            if acc > best_acc:
                best_acc = acc
                best_params = params
                best_E, best_H = E, H
                print(f"New best: E={E}, H={H}, val_acc={acc:.4f}", file=sys.stderr)

    # retrain on full data with best config
    print(f"Retraining on full data with E={best_E}, H={best_H}", file=sys.stderr)
    full_rng = np.random.default_rng(SEED + 9999)
    _, final_params = train_eval(X, y, X[:1], y[:1], d, best_E, best_H, C, epochs, full_rng)
    emb, W1, b1, W2, b2 = final_params

    # write weights.bin
    magic = 0x454D4244  # 'EMBD'
    header = struct.pack("<I4i", magic, d, best_E, best_H, C)
    # flatten embeddings: (d, 256, E) -> (d*256*E)
    emb_flat = emb.astype("<f4").tobytes()
    W1_bytes = W1.astype("<f4").tobytes()
    b1_bytes = b1.astype("<f4").tobytes()
    W2_bytes = W2.astype("<f4").tobytes()
    b2_bytes = b2.astype("<f4").tobytes()
    out = header + emb_flat + W1_bytes + b1_bytes + W2_bytes + b2_bytes
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-embedding inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: one byte class index (0 or 1).
 * Weights format: magic(0x454D4244), int32 d, E, H, C; then float32 embeddings[d][256][E],
 * W1[d*E][H], b1[H], W2[H][C], b2[C]. All little-endian. */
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
    if (nw < 20 || hd[0] != 0x454D4244) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (C != 2 || d <= 0 || E <= 0 || H <= 0) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 20L + 4L * ((long)d * 256 * E + (long)d * E * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + (long)d * 256 * E;
    const float *b1 = W1 + (long)d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = (float *)malloc(sizeof(float) * H);
    float *scores = (float *)malloc(sizeof(float) * C);
    float *input_vec = (float *)malloc(sizeof(float) * d * E);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // gather embeddings into input_vec
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * E;
            memcpy(input_vec + (long)j * E, e, sizeof(float) * E);
        }

        // hidden layer: ReLU(input_vec @ W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int idx = 0; idx < d * E; idx++) {
                sum += input_vec[idx] * W1[(long)idx * H + h];
            }
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // output layer
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) {
                sum += hidden[h] * W2[(long)h * C + c];
            }
            scores[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(hidden); free(scores); free(input_vec);
    if (x) free(x);
    return 0;
}
```