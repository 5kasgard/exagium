```hypothesis
Factorization Machines (label-fm) learn per-value embeddings and model all pairwise feature interactions via dot products, which is ideal for tabular data with mixed ordinal/categorical columns like Adult. Shared embeddings across classes keep parameters small (~150KB for K=8) and inference fast (O(d^2*K) ≈ 750 FLOPs/item), targeting >0.87 accuracy at <1000 Ir/item. If dev accuracy ≤0.86 or Ir/item ≥2000, the approach fails to beat label-gbdt or label-mlp16 respectively.
```
```python
import json, math, struct, sys
import numpy as np

K_CHOICES = [4, 8, 16]
LR_CHOICES = [0.01, 0.03, 0.1]
L2_CHOICES = [1e-4, 1e-3]
SEED = 1
BATCH = 256
MAX_EPOCHS = 50
PATIENCE = 5

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax(x):
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)

def fm_forward(X, bias, linear, embed, K):
    n, d = X.shape
    C = bias.shape[0]
    logits = np.broadcast_to(bias, (n, C)).copy()
    for j in range(d):
        logits += linear[j, X[:, j], :]
    pairwise = np.zeros(n, dtype=np.float32)
    for i in range(d):
        ei = embed[i, X[:, i], :]
        for j in range(i + 1, d):
            ej = embed[j, X[:, j], :]
            pairwise += (ei * ej).sum(axis=1)
    logits += pairwise[:, None]
    return logits

def train_fm(X_train, y_train, X_val, y_val, d, C, K, lr, l2, rng):
    bias = np.zeros(C, dtype=np.float32)
    linear = rng.normal(0, 0.01, (d, 256, C)).astype(np.float32)
    embed = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)
    m_bias, v_bias = np.zeros_like(bias), np.zeros_like(bias)
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_emb, v_emb = np.zeros_like(embed), np.zeros_like(embed)
    n_train = X_train.shape[0]
    best_val_loss = float('inf')
    best_params = None
    patience_counter = 0
    t = 0
    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n_train)
        for s in range(0, n_train, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X_train[idx], y_train[idx]
            nb = len(yb)
            logits = fm_forward(Xb, bias, linear, embed, K)
            probs = softmax(logits)
            probs[np.arange(nb), yb] -= 1.0
            grad_logits = probs / nb
            g_bias = grad_logits.sum(axis=0)
            g_linear = np.zeros_like(linear)
            for j in range(d):
                np.add.at(g_linear[j], Xb[:, j], grad_logits)
            g_embed = np.zeros_like(embed)
            for i in range(d):
                ei = embed[i, Xb[:, i], :]
                for j in range(i + 1, d):
                    ej = embed[j, Xb[:, j], :]
                    g_pair = grad_logits.sum(axis=1)
                    np.add.at(g_embed[i], Xb[:, i], (g_pair[:, None] * ej))
                    np.add.at(g_embed[j], Xb[:, j], (g_pair[:, None] * ei))
            g_bias += l2 * bias
            g_linear += l2 * linear
            g_embed += l2 * embed
            t += 1
            beta1, beta2, eps = 0.9, 0.999, 1e-8
            for param, grad, m, v in [(bias, g_bias, m_bias, v_bias),
                                       (linear, g_linear, m_lin, v_lin),
                                       (embed, g_embed, m_emb, v_emb)]:
                m *= beta1; m += (1 - beta1) * grad
                v *= beta2; v += (1 - beta2) * grad * grad
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                param -= lr * m_hat / (np.sqrt(v_hat) + eps)
        val_logits = fm_forward(X_val, bias, linear, embed, K)
        val_probs = softmax(val_logits)
        val_loss = -np.log(val_probs[np.arange(len(y_val)), y_val] + 1e-12).mean()
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_params = (bias.copy(), linear.copy(), embed.copy())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                break
    return best_params

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = len(X)
    split = int(n * 0.8)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]
    rng = np.random.default_rng(SEED)
    best_val_acc = -1
    best_config = None
    for K in K_CHOICES:
        for lr in LR_CHOICES:
            for l2 in L2_CHOICES:
                print(f"Trying K={K}, lr={lr}, l2={l2}", file=sys.stderr)
                params = train_fm(X_train, y_train, X_val, y_val, d, C, K, lr, l2, rng)
                if params is None:
                    continue
                bias, linear, embed = params
                val_logits = fm_forward(X_val, bias, linear, embed, K)
                val_pred = val_logits.argmax(axis=1)
                val_acc = (val_pred == y_val).mean()
                print(f"  Val acc: {val_acc:.4f}", file=sys.stderr)
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    best_config = (K, lr, l2)
    K, lr, l2 = best_config
    print(f"Best config: K={K}, lr={lr}, l2={l2}, val_acc={best_val_acc:.4f}", file=sys.stderr)
    bias = np.zeros(C, dtype=np.float32)
    linear = rng.normal(0, 0.01, (d, 256, C)).astype(np.float32)
    embed = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)
    m_bias, v_bias = np.zeros_like(bias), np.zeros_like(bias)
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_emb, v_emb = np.zeros_like(embed), np.zeros_like(embed)
    n_full = X.shape[0]
    t = 0
    for epoch in range(50):
        order = rng.permutation(n_full)
        for s in range(0, n_full, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X[idx], y[idx]
            nb = len(yb)
            logits = fm_forward(Xb, bias, linear, embed, K)
            probs = softmax(logits)
            probs[np.arange(nb), yb] -= 1.0
            grad_logits = probs / nb
            g_bias = grad_logits.sum(axis=0)
            g_linear = np.zeros_like(linear)
            for j in range(d):
                np.add.at(g_linear[j], Xb[:, j], grad_logits)
            g_embed = np.zeros_like(embed)
            for i in range(d):
                ei = embed[i, Xb[:, i], :]
                for j in range(i + 1, d):
                    ej = embed[j, Xb[:, j], :]
                    g_pair = grad_logits.sum(axis=1)
                    np.add.at(g_embed[i], Xb[:, i], (g_pair[:, None] * ej))
                    np.add.at(g_embed[j], Xb[:, j], (g_pair[:, None] * ei))
            g_bias += l2 * bias
            g_linear += l2 * linear
            g_embed += l2 * embed
            t += 1
            beta1, beta2, eps = 0.9, 0.999, 1e-8
            for param, grad, m, v in [(bias, g_bias, m_bias, v_bias),
                                       (linear, g_linear, m_lin, v_lin),
                                       (embed, g_embed, m_emb, v_emb)]:
                m *= beta1; m += (1 - beta1) * grad
                v *= beta2; v += (1 - beta2) * grad * grad
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                param -= lr * m_hat / (np.sqrt(v_hat) + eps)
    out = struct.pack("<4i", 0x464D5F31, d, K, C)
    out += bias.astype("<f4").tobytes()
    out += linear.astype("<f4").tobytes()
    out += embed.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x464D5F31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d < 1 || K < 1) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * C + 4L * d * 256 * C + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *bias = (const float *)(hd + 4);
    const float *linear = bias + C;
    const float *embed = linear + (long)d * 256 * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) scores[c] = bias[c];
        for (int j = 0; j < d; j++) {
            const float *lin_j = linear + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) scores[c] += lin_j[c];
        }
        float pairwise = 0.0f;
        for (int i1 = 0; i1 < d; i1++) {
            const float *ei = embed + ((long)i1 * 256 + xi[i1]) * K;
            for (int i2 = i1 + 1; i2 < d; i2++) {
                const float *ej = embed + ((long)i2 * 256 + xi[i2]) * K;
                float dot = 0.0f;
                for (int kk = 0; kk < K; kk++) dot += ei[kk] * ej[kk];
                pairwise += dot;
            }
        }
        for (int c = 0; c < C; c++) scores[c] += pairwise;
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```