```hypothesis
Family: label-embed (position-specific character embeddings + linear classifier).
Why: The input is 16 categorical bytes; one-hot encoding (label-linear) uses 4096 sparse features. Learned embeddings of dimension D=8 reduce this to 128 dense features, capturing character similarities (e.g., letters share structure) and position-specific patterns. A linear classifier on top should generalize better than label-linear, and inference is just 16 small table lookups plus a 128x65 matrix multiply, which is fast. The model has ~16*256*8 + 128*65 ≈ 32k parameters, fitting in cache.
Failure: If dev accuracy ≤ label-linear (0.3375) or CPU cost per item exceeds label-linear (7359 Ir/item) due to the larger matrix multiply, the hypothesis fails.
```

```python
import json, struct, sys, math
import numpy as np

def load_records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def train_model(X_train, y_train, d, C, D, lr, epochs, seed):
    n_train = X_train.shape[0]
    rng = np.random.default_rng(seed)
    embeddings = rng.normal(0, 0.01, size=(d, 256, D)).astype(np.float32)
    W = rng.normal(0, 0.01, size=(d*D, C)).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)

    beta1, beta2, eps = 0.9, 0.999, 1e-8
    m_emb = np.zeros_like(embeddings); v_emb = np.zeros_like(embeddings)
    m_W = np.zeros_like(W); v_W = np.zeros_like(W)
    m_b = np.zeros_like(b); v_b = np.zeros_like(b)
    t = 0

    batch_size = 64
    L2 = 1e-4

    for epoch in range(epochs):
        order = rng.permutation(n_train)
        for start in range(0, n_train, batch_size):
            idx = order[start:start+batch_size]
            Xb = X_train[idx]
            yb = y_train[idx]
            B = Xb.shape[0]

            # Forward
            emb = embeddings[np.arange(d), Xb.T].transpose(1,0,2)  # (B, d, D)
            flat = emb.reshape(B, d*D)
            logits = flat @ W + b
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = probs
            grad_logits[np.arange(B), yb] -= 1.0
            grad_logits /= B

            grad_W = flat.T @ grad_logits
            grad_b = grad_logits.sum(axis=0)
            grad_flat = grad_logits @ W.T
            grad_emb = grad_flat.reshape(B, d, D)

            grad_embeddings = np.zeros_like(embeddings)
            for j in range(d):
                np.add.at(grad_embeddings[j], Xb[:, j], grad_emb[:, j, :])
            grad_embeddings += L2 * embeddings
            grad_W += L2 * W

            t += 1
            # Adam updates
            m_emb = beta1 * m_emb + (1 - beta1) * grad_embeddings
            v_emb = beta2 * v_emb + (1 - beta2) * (grad_embeddings ** 2)
            m_emb_hat = m_emb / (1 - beta1 ** t)
            v_emb_hat = v_emb / (1 - beta2 ** t)
            embeddings -= lr * m_emb_hat / (np.sqrt(v_emb_hat) + eps)

            m_W = beta1 * m_W + (1 - beta1) * grad_W
            v_W = beta2 * v_W + (1 - beta2) * (grad_W ** 2)
            m_W_hat = m_W / (1 - beta1 ** t)
            v_W_hat = v_W / (1 - beta2 ** t)
            W -= lr * m_W_hat / (np.sqrt(v_W_hat) + eps)

            m_b = beta1 * m_b + (1 - beta1) * grad_b
            v_b = beta2 * v_b + (1 - beta2) * (grad_b ** 2)
            m_b_hat = m_b / (1 - beta1 ** t)
            v_b_hat = v_b / (1 - beta2 ** t)
            b -= lr * m_b_hat / (np.sqrt(v_b_hat) + eps)

    return embeddings, W, b

def evaluate(X, y, embeddings, W, b, d, C, D):
    B = 1024
    n = X.shape[0]
    correct = 0
    for start in range(0, n, B):
        end = min(start+B, n)
        Xb = X[start:end]
        yb = y[start:end]
        emb = embeddings[np.arange(d), Xb.T].transpose(1,0,2)
        flat = emb.reshape(-1, d*D)
        logits = flat @ W + b
        pred = np.argmax(logits, axis=1)
        correct += (pred == yb).sum()
    return correct / n

def main():
    card = json.load(open(sys.argv[1]))
    X_records = load_records(sys.argv[2])
    y_records = load_records(sys.argv[3])
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(X_records), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in y_records], dtype=np.int64)
    n = X.shape[0]
    split = int(0.8 * n)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    # Hyperparameter grid
    configs = []
    for D in [4, 8, 16]:
        for lr in [0.01, 0.03]:
            for epochs in [30, 50]:
                configs.append((D, lr, epochs))

    best_acc = -1.0
    best_config = None
    best_emb = best_W = best_b = None

    for idx, (D, lr, epochs) in enumerate(configs):
        seed = 12345 + idx
        emb, W, b = train_model(X_train, y_train, d, C, D, lr, epochs, seed)
        acc = evaluate(X_val, y_val, emb, W, b, d, C, D)
        print(f"Config D={D} lr={lr} epochs={epochs} val_acc={acc:.4f}")
        if acc > best_acc:
            best_acc = acc
            best_config = (D, lr, epochs)
            best_emb, best_W, best_b = emb, W, b

    print(f"Best config: D={best_config[0]} lr={best_config[1]} epochs={best_config[2]} val_acc={best_acc:.4f}")

    # Retrain on full data with best config (using a fixed seed for final model)
    D, lr, epochs = best_config
    final_seed = 1
    emb, W, b = train_model(X, y, d, C, D, lr, epochs, final_seed)

    # Write weights
    magic = 0x454D4244  # 'EMBD'
    with open(sys.argv[4], "wb") as f:
        f.write(struct.pack("<4i", magic, d, D, C))
        f.write(best_emb.astype("<f4").tobytes())
        f.write(best_W.astype("<f4").tobytes())
        f.write(best_b.astype("<f4").tobytes())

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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    uint32_t magic = hd[0];
    int d = hd[1], D = hd[2], C = hd[3];
    if (magic != 0x454D4244) { fprintf(stderr, "bad magic\n"); return 3; }
    if (d != 16 || C != 65) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long total_floats = (long)d * 256 * D + (long)d * D * C + C;
    if (nw != 16 + 4 * total_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *embeddings = (float *)(wb + 16);
    float *W = embeddings + (long)d * 256 * D;
    float *b = W + (long)d * D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *flat = malloc(sizeof(float) * d * D);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            unsigned char byte = xi[j];
            const float *emb = embeddings + ((long)j * 256 + byte) * D;
            memcpy(flat + j * D, emb, D * sizeof(float));
        }
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int idx = 0; idx < d * D; idx++) {
                sum += flat[idx] * W[(long)idx * C + c];
            }
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }

    free(flat);
    free(logits);
    free(wb);
    if (x) free(x);
    return 0;
}
```