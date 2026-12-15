```hypothesis
Family: label-emb-mlp — position-specific byte embeddings (size E) followed by one ReLU hidden layer (size H) and a linear output layer.
Why: Embeddings group similar bytes (e.g., letters, punctuation), position-specificity preserves n-gram order, and the hidden layer captures interactions. This should smooth n-gram statistics better than Kneser-Ney on small data.
Failure signal: dev accuracy below 0.45 indicates insufficient capacity or overfitting.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR_GRID = [1e-3, 3e-3]
L2_GRID = [1e-4, 1e-5]
E_GRID = [8, 16, 32]
H_GRID = [32, 64, 128]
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

def train_eval(X_tr, y_tr, X_va, y_va, d, C, E, H, lr, l2, epochs, seed):
    rng = np.random.default_rng(seed)
    # embeddings: [d, 256, E]
    Emb = (rng.uniform(-1, 1, (d, 256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    # W1: [d*E, H], b1: [H]
    W1 = (rng.uniform(-1, 1, (d*E, H)) * math.sqrt(6.0 / (d*E))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    # W2: [H, C], b2: [C]
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [Emb, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n_tr = X_tr.shape[0]
    def sg(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    for _ in range(epochs):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_tr[idx], y_tr[idx]
            # forward
            # concat embeddings: [batch, d*E]
            concat = np.zeros((len(xb), d*E), np.float32)
            for j in range(d):
                concat[:, j*E:(j+1)*E] = Emb[j, xb[:, j]]
            hidden_pre = concat @ W1 + b1
            hidden = np.maximum(hidden_pre, 0)
            logits = hidden @ W2 + b2
            g = sg(logits, yb)  # [batch, C]
            # backward
            gW2 = hidden.T @ g + l2 * W2
            gb2 = g.sum(0)
            gh = g @ W2.T * (hidden_pre > 0)
            gW1 = concat.T @ gh + l2 * W1
            gb1 = gh.sum(0)
            # gEmb: [d, 256, E]
            gEmb = np.zeros_like(Emb)
            for j in range(d):
                # gh[:, j*E:(j+1)*E] has shape [batch, E]
                # xb[:, j] gives byte indices
                np.add.at(gEmb[j], xb[:, j], gh[:, j*E:(j+1)*E])
            gEmb += l2 * Emb
            grads = [gEmb, gW1, gb1, gW2, gb2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    # validation accuracy
    concat_va = np.zeros((X_va.shape[0], d*E), np.float32)
    for j in range(d):
        concat_va[:, j*E:(j+1)*E] = Emb[j, X_va[:, j]]
    hidden_va = np.maximum(concat_va @ W1 + b1, 0)
    logits_va = hidden_va @ W2 + b2
    pred = logits_va.argmax(axis=1)
    acc = (pred == y_va).mean()
    return acc, params

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    split = int(0.8 * n)
    idx = np.arange(n)
    # tuning split is last 20% in file order
    tr_idx, va_idx = idx[:split], idx[split:]
    X_tr, y_tr = X[tr_idx], y[tr_idx]
    X_va, y_va = X[va_idx], y[va_idx]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(X_tr)))

    best_acc = -1
    best_params = None
    best_cfg = None
    for E in E_GRID:
        for H in H_GRID:
            for lr in LR_GRID:
                for l2 in L2_GRID:
                    seed = SEED + E*1000 + H*100 + int(lr*1e5) + int(l2*1e7)
                    acc, params = train_eval(X_tr, y_tr, X_va, y_va, d, C, E, H, lr, l2, epochs, seed)
                    if acc > best_acc:
                        best_acc = acc
                        best_params = params
                        best_cfg = (E, H, lr, l2)
    print(f"Best cfg: E={best_cfg[0]}, H={best_cfg[1]}, lr={best_cfg[2]}, l2={best_cfg[3]}, val_acc={best_acc:.4f}", file=sys.stderr)
    # retrain on full data with best config
    E, H, lr, l2 = best_cfg
    seed = SEED + 9999
    _, final_params = train_eval(X, y, X[:1], y[:1], d, C, E, H, lr, l2, epochs, seed)
    Emb, W1, b1, W2, b2 = final_params
    # write weights: magic, d, E, H, C; then Emb[d,256,E], W1[d*E,H], b1[H], W2[H,C], b2[C]
    magic = 0x454D4231  # 'EMB1'
    header = struct.pack("<5i", magic, d, E, H, C)
    out = header
    out += Emb.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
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
    if (nw < 20 || hd[0] != 0x454D4231) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected_floats = (long)d * 256 * E + (long)d * E * H + H + (long)H * C + C;
    if (nw != 20 + 4 * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *Emb = (const float *)(hd + 5);
    const float *W1 = Emb + (long)d * 256 * E;
    const float *b1 = W1 + (long)d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *concat = malloc(sizeof(float) * d * E);
    float *hidden = malloc(sizeof(float) * H);
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // build concat embeddings
        for (int j = 0; j < d; j++) {
            const float *e = Emb + ((long)j * 256 + xi[j]) * E;
            memcpy(concat + j * E, e, E * sizeof(float));
        }
        // hidden = ReLU(concat @ W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int k = 0; k < d * E; k++) sum += concat[k] * W1[(long)k * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        // scores = hidden @ W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
            scores[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```