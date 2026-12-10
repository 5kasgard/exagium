```hypothesis
A character-level CNN with learned embeddings and global max-pooling captures local n-gram statistics while sharing parameters across positions, generalizing better than fixed n-grams. It should beat Kneser-Ney (0.5157) by learning distributed representations of characters and composable features. If dev accuracy ≤ 0.5157 or inference cost exceeds label-linear by >10×, the hypothesis fails.
```

```python
"""Character CNN for next-byte prediction: embed(256→E) → Conv1D(K, F, ReLU) → GlobalMaxPool → Linear(F→C).
Train: deterministic Adam, grid-search on last 20% of train.in (tuning split), final train on all data.
Weights: magic 0x434E4E31, int32 E,K,F,C; float32 emb[256*E], conv_w[K*E*F], conv_b[F], lin_w[F*C], lin_b[C]."""
import json, math, struct, sys, itertools

import numpy as np

SEED = 1
BATCH = 128
EPOCHS_GRID = 15
EPOCHS_FINAL = 40
LR_GRID = [1e-3, 3e-3]
L2_GRID = [1e-4, 1e-5]
E_GRID = [16, 32]
F_GRID = [32, 64]
K_GRID = [3, 5]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


class CharCNN:
    def __init__(self, E, K, F, C, rng):
        self.E, self.K, self.F, self.C = E, K, F, C
        self.emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / (256 + E))).astype(np.float32)
        self.conv_w = (rng.uniform(-1, 1, (K, E, F)) * math.sqrt(6.0 / (K * E))).astype(np.float32)
        self.conv_b = np.zeros(F, np.float32)
        self.lin_w = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / (F + C))).astype(np.float32)
        self.lin_b = np.zeros(C, np.float32)
        self.params = [self.emb, self.conv_w, self.conv_b, self.lin_w, self.lin_b]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0

    def forward(self, X):  # X: (N, 16) uint8
        N = X.shape[0]
        # embed
        emb_seq = self.emb[X]  # (N, 16, E)
        # conv1d
        L = 16 - self.K + 1
        conv_out = np.zeros((N, L, self.F), np.float32)
        for i in range(L):
            window = emb_seq[:, i:i + self.K].reshape(N, -1)  # (N, K*E)
            conv_out[:, i] = window @ self.conv_w.reshape(-1, self.F) + self.conv_b
        conv_out = np.maximum(conv_out, 0)  # ReLU
        # global max pool
        pooled = conv_out.max(axis=1)  # (N, F)
        # linear
        logits = pooled @ self.lin_w + self.lin_b  # (N, C)
        return logits, (emb_seq, conv_out, pooled)

    def loss_grad(self, logits, y):
        N = logits.shape[0]
        max_logits = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(N), y] -= 1.0
        probs /= N
        loss = -np.log(np.maximum(probs[np.arange(N), y] + 1.0 / N, 1e-12)).mean()
        return loss, probs.astype(np.float32)

    def backward(self, X, y, cache, grad_out):
        emb_seq, conv_out, pooled = cache
        N = X.shape[0]
        L = 16 - self.K + 1
        # linear grad
        grad_lin_w = pooled.T @ grad_out
        grad_lin_b = grad_out.sum(axis=0)
        grad_pooled = grad_out @ self.lin_w.T  # (N, F)
        # max pool grad
        grad_conv = np.zeros_like(conv_out)
        max_mask = (conv_out == pooled[:, None, :])  # (N, L, F)
        # distribute equally among max positions
        count = max_mask.sum(axis=1, keepdims=True)
        grad_conv[max_mask] = (grad_pooled[:, None, :] / count)[max_mask]
        # ReLU grad
        grad_conv[conv_out <= 0] = 0
        # conv grad
        grad_conv_w = np.zeros_like(self.conv_w)
        grad_conv_b = grad_conv.sum(axis=(0, 1))
        grad_emb_seq = np.zeros_like(emb_seq)
        for i in range(L):
            window = emb_seq[:, i:i + self.K].reshape(N, -1)  # (N, K*E)
            grad_conv_w += window.T @ grad_conv[:, i]
            grad_emb_seq[:, i:i + self.K] += (grad_conv[:, i] @ self.conv_w.reshape(self.F, -1).T).reshape(N, self.K, self.E)
        grad_conv_w = grad_conv_w.reshape(self.K, self.E, self.F)
        # emb grad (accumulate)
        grad_emb = np.zeros_like(self.emb)
        np.add.at(grad_emb, X, grad_emb_seq)
        return [grad_emb, grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]

    def adam_step(self, grads, lr, l2, beta1=0.9, beta2=0.999, eps=1e-8):
        self.t += 1
        for i, (p, g) in enumerate(zip(self.params, grads)):
            g = g + l2 * p
            self.m[i] = beta1 * self.m[i] + (1 - beta1) * g
            self.v[i] = beta2 * self.v[i] + (1 - beta2) * g * g
            m_hat = self.m[i] / (1 - beta1 ** self.t)
            v_hat = self.v[i] / (1 - beta2 ** self.t)
            p -= lr * m_hat / (np.sqrt(v_hat) + eps)

    def save(self, path):
        magic = 0x434E4E31
        hdr = struct.pack("<5i", magic, self.E, self.K, self.F, self.C)
        with open(path, "wb") as f:
            f.write(hdr)
            f.write(self.emb.astype("<f4").tobytes())
            f.write(self.conv_w.astype("<f4").tobytes())
            f.write(self.conv_b.astype("<f4").tobytes())
            f.write(self.lin_w.astype("<f4").tobytes())
            f.write(self.lin_b.astype("<f4").tobytes())


def evaluate(model, X, y):
    logits, _ = model.forward(X)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()


def train_model(X_tr, y_tr, X_val, y_val, E, K, F, C, lr, l2, epochs, rng):
    model = CharCNN(E, K, F, C, rng)
    n = X_tr.shape[0]
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_tr[idx], y_tr[idx]
            logits, cache = model.forward(xb)
            loss, grad_out = model.loss_grad(logits, yb)
            grads = model.backward(xb, yb, cache, grad_out)
            model.adam_step(grads, lr, l2)
    return model, evaluate(model, X_val, y_val)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    best_acc, best_cfg, best_model = -1, None, None
    for E, K, F, lr, l2 in itertools.product(E_GRID, K_GRID, F_GRID, LR_GRID, L2_GRID):
        model, acc = train_model(X_tr, y_tr, X_val, y_val, E, K, F, C, lr, l2, EPOCHS_GRID, rng)
        if acc > best_acc:
            best_acc, best_cfg, best_model = acc, (E, K, F, lr, l2), model
            print(f"New best: E={E} K={K} F={F} lr={lr} l2={l2} acc={acc:.4f}", file=sys.stderr)

    print(f"Final config: {best_cfg} val_acc={best_acc:.4f}", file=sys.stderr)
    E, K, F, lr, l2 = best_cfg
    # retrain on all data
    rng_final = np.random.default_rng(SEED)
    final_model, _ = train_model(X, y, X_val, y_val, E, K, F, C, lr, l2, EPOCHS_FINAL, rng_final)
    final_model.save(sys.argv[4])


if __name__ == "__main__":
    main()
```

```c
/* CharCNN inference: ./infer weights.bin in.rec N
 * Input record: 16 raw bytes. Output record: 1 byte class index (argmax). */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int E = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (C < 1 || C > 256 || E < 1 || K < 1 || F < 1 || K > 16) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20L + 4L * (256L * E + (long)K * E * F + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld != %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *conv_w = emb + 256L * E;
    const float *conv_b = conv_w + (long)K * E * F;
    const float *lin_w = conv_b + F;
    const float *lin_b = lin_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_seq = malloc(16 * E * sizeof(float));
    float *conv_out = malloc((16 - K + 1) * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        // embed
        for (int t = 0; t < 16; t++) {
            const float *e = emb + (long)xi[t] * E;
            memcpy(emb_seq + t * E, e, E * sizeof(float));
        }

        // conv1d + ReLU
        int L = 16 - K + 1;
        for (int p = 0; p < L; p++) {
            for (int f = 0; f < F; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    const float *w = conv_w + ((long)kk * E + 0) * F + f;
                    const float *e = emb_seq + (p + kk) * E;
                    for (int d = 0; d < E; d++) sum += e[d] * w[d * F];
                }
                conv_out[p * F + f] = sum > 0 ? sum : 0;
            }
        }

        // global max pool
        for (int f = 0; f < F; f++) {
            float mx = conv_out[f];
            for (int p = 1; p < L; p++) {
                float v = conv_out[p * F + f];
                if (v > mx) mx = v;
            }
            pooled[f] = mx;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * lin_w[(long)f * C + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```