```hypothesis
Family: label-embed (per-position byte embeddings + optional hidden layer).
Why: Low-rank factorization of the linear model's 16*256*65 weight matrix reduces overfitting on 24k samples; embeddings capture byte similarity; a small ReLU layer adds position interactions.
Failure: Dev accuracy ≤ 0.3375 (label-linear) or inference cost >2× label-linear.
```
```python
import json, math, struct, sys

import numpy as np

SEED = 1


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def train_model(X, y, C, E, H, lr, l2, batch, epochs, rng):
    d = X.shape[1]
    emb = rng.normal(0, 0.01, size=(d, 256, E)).astype(np.float32)
    if H > 0:
        W1 = rng.normal(0, math.sqrt(2.0 / (d * E)), size=(d * E, H)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = rng.normal(0, math.sqrt(2.0 / H), size=(H, C)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [emb, W1, b1, W2, b2]
    else:
        W_out = rng.normal(0, math.sqrt(2.0 / (d * E)), size=(d * E, C)).astype(np.float32)
        b_out = np.zeros(C, np.float32)
        params = [emb, W_out, b_out]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = X.shape[0]
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            x_batch = X[idx]
            y_batch = y[idx]
            batch_size = x_batch.shape[0]
            emb_out = np.zeros((batch_size, d * E), np.float32)
            for j in range(d):
                emb_out[:, j * E:(j + 1) * E] = emb[j, x_batch[:, j]]
            if H > 0:
                h = np.maximum(emb_out @ W1 + b1, 0)
                logits = h @ W2 + b2
                probs = np.exp(logits - logits.max(axis=1, keepdims=True))
                probs /= probs.sum(axis=1, keepdims=True)
                probs[np.arange(batch_size), y_batch] -= 1
                probs /= batch_size
                grad_W2 = h.T @ probs + l2 * W2
                grad_b2 = probs.sum(0)
                grad_h = probs @ W2.T
                grad_h *= (h > 0)
                grad_W1 = emb_out.T @ grad_h + l2 * W1
                grad_b1 = grad_h.sum(0)
                grad_emb_out = grad_h @ W1.T
                grad_emb = np.zeros_like(emb)
                for j in range(d):
                    np.add.at(grad_emb[j], x_batch[:, j], grad_emb_out[:, j * E:(j + 1) * E])
                grads = [grad_emb, grad_W1, grad_b1, grad_W2, grad_b2]
            else:
                logits = emb_out @ W_out + b_out
                probs = np.exp(logits - logits.max(axis=1, keepdims=True))
                probs /= probs.sum(axis=1, keepdims=True)
                probs[np.arange(batch_size), y_batch] -= 1
                probs /= batch_size
                grad_W_out = emb_out.T @ probs + l2 * W_out
                grad_b_out = probs.sum(0)
                grad_emb_out = probs @ W_out.T
                grad_emb = np.zeros_like(emb)
                for j in range(d):
                    np.add.at(grad_emb[j], x_batch[:, j], grad_emb_out[:, j * E:(j + 1) * E])
                grads = [grad_emb, grad_W_out, grad_b_out]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params


def evaluate(X, y, C, params, H):
    d = X.shape[1]
    E = params[0].shape[2]
    emb = params[0]
    if H > 0:
        W1, b1, W2, b2 = params[1], params[2], params[3], params[4]
        emb_out = np.zeros((X.shape[0], d * E), np.float32)
        for j in range(d):
            emb_out[:, j * E:(j + 1) * E] = emb[j, X[:, j]]
        h = np.maximum(emb_out @ W1 + b1, 0)
        logits = h @ W2 + b2
    else:
        W_out, b_out = params[1], params[2]
        emb_out = np.zeros((X.shape[0], d * E), np.float32)
        for j in range(d):
            emb_out[:, j * E:(j + 1) * E] = emb[j, X[:, j]]
        logits = emb_out @ W_out + b_out
    preds = logits.argmax(axis=1)
    return (preds == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    rng = np.random.default_rng(SEED)

    n = X.shape[0]
    tune_size = n // 5
    train_X, tune_X = X[:-tune_size], X[-tune_size:]
    train_y, tune_y = y[:-tune_size], y[-tune_size:]

    best_acc = -1.0
    best_hyper = None
    for E in [32, 64, 128]:
        for H in [0, 64]:
            for lr in [0.01, 0.003]:
                params = train_model(train_X, train_y, C, E, H, lr, 1e-4, 64, 20, rng)
                acc = evaluate(tune_X, tune_y, C, params, H)
                if acc > best_acc:
                    best_acc = acc
                    best_hyper = (E, H, lr)
    print(f"Best hyperparams: E={best_hyper[0]}, H={best_hyper[1]}, lr={best_hyper[2]}, tune_acc={best_acc:.4f}")

    E, H, lr = best_hyper
    final_params = train_model(X, y, C, E, H, lr, 1e-4, 64, 20, rng)

    emb = final_params[0]
    out = struct.pack("<5i", 0x454D4244, d, E, H, C)
    out += emb.astype("<f4").tobytes()
    if H > 0:
        W1, b1, W2, b2 = final_params[1], final_params[2], final_params[3], final_params[4]
        out += W1.astype("<f4").tobytes()
        out += b1.astype("<f4").tobytes()
        out += W2.astype("<f4").tobytes()
        out += b2.astype("<f4").tobytes()
    else:
        W_out, b_out = final_params[1], final_params[2]
        out += W_out.astype("<f4").tobytes()
        out += b_out.astype("<f4").tobytes()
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
    if (nw < 20 || hd[0] != 0x454D4244) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20;
    expected += (long)d * 256 * E * 4;
    if (H > 0) {
        expected += (long)d * E * H * 4;
        expected += H * 4;
        expected += (long)H * C * 4;
        expected += C * 4;
    } else {
        expected += (long)d * E * C * 4;
        expected += C * 4;
    }
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1, *b1, *W2, *b2, *W_out, *b_out;
    if (H > 0) {
        W1 = emb + (long)d * 256 * E;
        b1 = W1 + (long)d * E * H;
        W2 = b1 + H;
        b2 = W2 + (long)H * C;
    } else {
        W_out = emb + (long)d * 256 * E;
        b_out = W_out + (long)d * E * C;
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_out = malloc(sizeof(float) * d * E);
    float *hidden = H ? malloc(sizeof(float) * H) : NULL;
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * E;
            for (int e_idx = 0; e_idx < E; e_idx++) {
                emb_out[j * E + e_idx] = e[e_idx];
            }
        }
        if (H > 0) {
            for (int h = 0; h < H; h++) {
                float sum = b1[h];
                for (int idx = 0; idx < d * E; idx++) {
                    sum += emb_out[idx] * W1[(long)idx * H + h];
                }
                hidden[h] = sum > 0 ? sum : 0;
            }
            for (int c = 0; c < C; c++) {
                float sum = b2[c];
                for (int h = 0; h < H; h++) {
                    sum += hidden[h] * W2[(long)h * C + c];
                }
                scores[c] = sum;
            }
        } else {
            for (int c = 0; c < C; c++) {
                float sum = b_out[c];
                for (int idx = 0; idx < d * E; idx++) {
                    sum += emb_out[idx] * W_out[(long)idx * C + c];
                }
                scores[c] = sum;
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (scores[c] > scores[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```