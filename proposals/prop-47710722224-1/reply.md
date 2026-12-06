```hypothesis
We propose a "label-cnn" family: a 1D convolutional network over learned byte embeddings. Character-level language modeling benefits from local n-gram features; a CNN with kernel size 3 captures trigrams while sharing parameters across positions, and global pooling aggregates sequence information. This should outperform Kneser-Ney (0.5157) by learning distributed representations and non-linear combinations, at lower CPU cost than GBDT. If dev accuracy is below 0.45, the model is insufficiently expressive or overfits.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
VOCAB = 256
SEQ_LEN = 16
KERNEL = 3
PAD = 1
CLASSES = 65

# Hyperparameter configs to try on tuning split (last 20% of train)
CONFIGS = [
    {"E": 32, "F": 128, "lr": 1e-3, "epochs": 80, "batch": 64, "l2": 1e-5},
    {"E": 64, "F": 128, "lr": 1e-3, "epochs": 80, "batch": 64, "l2": 1e-5},
    {"E": 32, "F": 256, "lr": 1e-3, "epochs": 80, "batch": 64, "l2": 1e-5},
]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def split_data(X, y, val_frac=0.2):
    n = X.shape[0]
    val_size = int(n * val_frac)
    idx = np.arange(n)
    train_idx, val_idx = idx[:-val_size], idx[-val_size:]
    return X[train_idx], y[train_idx], X[val_idx], y[val_idx]

class CNN:
    def __init__(self, E, F, rng):
        self.E, self.F = E, F
        # embedding: (V, E)
        self.emb = rng.normal(0, 0.01, (VOCAB, E)).astype(np.float32)
        # conv weight: (F, E, K)
        self.Wc = rng.normal(0, math.sqrt(2.0 / (E * KERNEL)), (F, E, KERNEL)).astype(np.float32)
        self.bc = np.zeros(F, np.float32)
        # dense weight: (C, F)
        self.Wd = rng.normal(0, math.sqrt(2.0 / F), (CLASSES, F)).astype(np.float32)
        self.bd = np.zeros(CLASSES, np.float32)
        # Adam state
        self.params = [self.emb, self.Wc, self.bc, self.Wd, self.bd]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0

    def forward(self, X):
        # X: (B, L) int32
        B, L = X.shape
        # embedding lookup
        emb_seq = self.emb[X]  # (B, L, E)
        # conv with padding
        pad_seq = np.pad(emb_seq, ((0,0),(PAD,PAD),(0,0)), mode='constant')
        # output (B, L, F)
        conv_out = np.zeros((B, L, self.F), np.float32)
        for f in range(self.F):
            for k in range(KERNEL):
                conv_out[:, :, f] += np.dot(pad_seq[:, k:k+L, :], self.Wc[f, :, k])
        conv_out += self.bc
        # ReLU
        relu_out = np.maximum(conv_out, 0)
        # global average pooling
        pool_out = relu_out.mean(axis=1)  # (B, F)
        # dense
        logits = pool_out @ self.Wd.T + self.bd  # (B, C)
        return logits, (emb_seq, conv_out, relu_out, pool_out)

    def loss_grad(self, logits, y):
        B = logits.shape[0]
        # softmax + cross-entropy gradient
        max_log = logits.max(axis=1, keepdims=True)
        exp_log = np.exp(logits - max_log)
        probs = exp_log / exp_log.sum(axis=1, keepdims=True)
        probs[np.arange(B), y] -= 1.0
        grad_logits = probs / B  # (B, C)
        loss = -np.log(probs[np.arange(B), y] + 1e-12).mean()
        return loss, grad_logits

    def backward(self, grad_logits, cache, X, y, l2):
        emb_seq, conv_out, relu_out, pool_out = cache
        B, L, E = emb_seq.shape
        F = self.F
        # dense grad
        grad_Wd = grad_logits.T @ pool_out  # (C, F)
        grad_bd = grad_logits.sum(axis=0)
        grad_pool = grad_logits @ self.Wd  # (B, F)
        # pool grad (average)
        grad_relu = grad_pool[:, None, :] / L  # (B, L, F)
        # ReLU grad
        grad_conv = grad_relu * (conv_out > 0)
        # conv grad
        pad_seq = np.pad(emb_seq, ((0,0),(PAD,PAD),(0,0)), mode='constant')
        grad_Wc = np.zeros_like(self.Wc)
        grad_bc = grad_conv.sum(axis=(0,1))
        grad_emb_pad = np.zeros_like(pad_seq)
        for f in range(F):
            for k in range(KERNEL):
                # grad_Wc[f, :, k] = sum_{b,t} grad_conv[b,t,f] * pad_seq[b, t+k, :]
                grad_Wc[f, :, k] = np.dot(grad_conv[:, :, f].T, pad_seq[:, k:k+L, :])
                # grad_emb_pad[b, t+k, :] += grad_conv[b,t,f] * Wc[f, :, k]
                grad_emb_pad[:, k:k+L, :] += grad_conv[:, :, f][:, None] * self.Wc[f, :, k]
        grad_emb = grad_emb_pad[:, PAD:PAD+L, :]
        # L2 regularization gradients
        grad_Wd += l2 * self.Wd
        grad_Wc += l2 * self.Wc
        grad_emb += l2 * self.emb  # but emb is only for used indices? We'll add to all for simplicity (small effect)
        # Adam update
        self.t += 1
        grads = [grad_emb, grad_Wc, grad_bc, grad_Wd, grad_bd]
        for i, (p, gr) in enumerate(zip(self.params, grads)):
            self.m[i] = 0.9 * self.m[i] + 0.1 * gr
            self.v[i] = 0.999 * self.v[i] + 0.001 * gr * gr
            m_hat = self.m[i] / (1 - 0.9 ** self.t)
            v_hat = self.v[i] / (1 - 0.999 ** self.t)
            p -= self.lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    def train_step(self, X, y, lr, l2):
        self.lr = lr
        logits, cache = self.forward(X)
        loss, grad_logits = self.loss_grad(logits, y)
        self.backward(grad_logits, cache, X, y, l2)
        return loss

    def predict(self, X):
        logits, _ = self.forward(X)
        return logits.argmax(axis=1)

    def save(self, path):
        # magic, E, F, K, C, L, V
        hdr = struct.pack("<7i", 0x434E4E31, self.E, self.F, KERNEL, CLASSES, SEQ_LEN, VOCAB)
        blob = hdr
        for p in self.params:
            blob += p.astype("<f4").tobytes()
        open(path, "wb").write(blob)

def evaluate(model, X, y):
    pred = model.predict(X)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    assert X.shape[1] == SEQ_LEN and card["classes"] == CLASSES

    X_train, y_train, X_val, y_val = split_data(X, y)

    best_acc = -1
    best_cfg = None
    best_model = None

    for cfg in CONFIGS:
        rng = np.random.default_rng(SEED)
        model = CNN(cfg["E"], cfg["F"], rng)
        print(f"Trying config {cfg}", file=sys.stderr)
        n_train = X_train.shape[0]
        for epoch in range(cfg["epochs"]):
            order = rng.permutation(n_train)
            for s in range(0, n_train, cfg["batch"]):
                idx = order[s:s+cfg["batch"]]
                model.train_step(X_train[idx], y_train[idx], cfg["lr"], cfg["l2"])
        acc = evaluate(model, X_val, y_val)
        print(f"  val acc: {acc:.4f}", file=sys.stderr)
        if acc > best_acc:
            best_acc = acc
            best_cfg = cfg
            best_model = model

    # Retrain on full data with best config
    print(f"Best config: {best_cfg}, val acc: {best_acc:.4f}", file=sys.stderr)
    rng = np.random.default_rng(SEED)
    model = CNN(best_cfg["E"], best_cfg["F"], rng)
    n_full = X.shape[0]
    for epoch in range(best_cfg["epochs"] + 20):  # a few more epochs
        order = rng.permutation(n_full)
        for s in range(0, n_full, best_cfg["batch"]):
            idx = order[s:s+best_cfg["batch"]]
            model.train_step(X[idx], y[idx], best_cfg["lr"], best_cfg["l2"])

    model.save(sys.argv[4])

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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 28 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int E = hd[1], F = hd[2], K = hd[3], C = hd[4], L = hd[5], V = hd[6];
    if (K != 3 || L != 16 || V != 256 || C != 65 || E <= 0 || F <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 28 + (long)V * E * 4 + (long)F * E * K * 4 + (long)F * 4 + (long)C * F * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(wb + 28);
    const float *Wc = emb + (long)V * E;
    const float *bc = Wc + (long)F * E * K;
    const float *Wd = bc + (long)F;
    const float *bd = Wd + (long)C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *emb_seq = malloc(sizeof(float) * L * E);
    float *conv_out = malloc(sizeof(float) * L * F);
    float *pool_out = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != L) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, L); return 3; }

        // embedding lookup
        for (int t = 0; t < L; t++) {
            const float *e = emb + xi[t] * E;
            memcpy(emb_seq + t * E, e, E * sizeof(float));
        }

        // conv with padding=1 (zero padding)
        for (int t = 0; t < L; t++) {
            for (int f = 0; f < F; f++) {
                float sum = bc[f];
                for (int kk = 0; kk < K; kk++) {
                    int src_t = t + kk - 1; // kk=0 -> t-1, kk=1 -> t, kk=2 -> t+1
                    if (src_t >= 0 && src_t < L) {
                        const float *e = emb_seq + src_t * E;
                        const float *w = Wc + (f * E * K) + kk * E;
                        for (int e_idx = 0; e_idx < E; e_idx++) {
                            sum += e[e_idx] * w[e_idx];
                        }
                    }
                }
                conv_out[t * F + f] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int t = 0; t < L; t++) sum += conv_out[t * F + f];
            pool_out[f] = sum / L;
        }

        // dense
        for (int c = 0; c < C; c++) {
            float sum = bd[c];
            const float *w = Wd + c * F;
            for (int f = 0; f < F; f++) sum += pool_out[f] * w[f];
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