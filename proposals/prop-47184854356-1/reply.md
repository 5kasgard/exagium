```hypothesis
Family: label-sharemlp (shared character embeddings with positional encodings + 2-layer MLP).
Why: Sharing embeddings across the 16 context positions captures character similarities (e.g., vowels behave alike) while learned positional encodings preserve order. A hidden ReLU layer adds nonlinear capacity beyond label-linear's single linear layer. This differs from label-linear (position-specific one-hot linear) and label-mlp16 (likely position-specific with small hidden layer). The model should exceed label-kn's 0.5157 by leveraging distributed representations; if dev accuracy stays below 0.50, the approach is insufficient for this data size.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 12345

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    np.random.seed(SEED)
    rng = np.random.default_rng(SEED)

    card = json.load(open(sys.argv[1]))
    X_bytes = records(sys.argv[2])
    y_bytes = records(sys.argv[3])

    class_chars = card["class_chars"]
    byte_to_class = np.full(256, 255, dtype=np.uint8)
    for idx, ch in enumerate(class_chars):
        byte_to_class[ord(ch)] = idx

    X = np.array([[byte_to_class[b] for b in x] for x in X_bytes], dtype=np.int32)
    y = np.array([byte_to_class[b[0]] for b in y_bytes], dtype=np.int64)
    n = X.shape[0]

    # validation split: last 20% in file order
    val_size = n // 5
    train_X, val_X = X[:-val_size], X[-val_size:]
    train_y, val_y = y[:-val_size], y[-val_size:]

    configs = [
        {"E": 64, "H": 128, "lr": 0.01, "epochs": 10, "batch": 64, "l2": 1e-4},
        {"E": 48, "H": 96, "lr": 0.01, "epochs": 10, "batch": 64, "l2": 1e-4},
        {"E": 64, "H": 128, "lr": 0.005, "epochs": 15, "batch": 128, "l2": 1e-4},
    ]

    best_val_acc = -1.0
    best_params = None
    best_cfg = None

    for cfg in configs:
        E, H, lr, epochs, batch, l2 = cfg["E"], cfg["H"], cfg["lr"], cfg["epochs"], cfg["batch"], cfg["l2"]
        # init
        embed = rng.normal(0, 0.01, (65, E)).astype(np.float32)
        pos_emb = rng.normal(0, 0.01, (16, E)).astype(np.float32)
        W1 = rng.normal(0, math.sqrt(2.0 / E), (E, H)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = rng.normal(0, math.sqrt(2.0 / H), (H, 65)).astype(np.float32)
        b2 = np.zeros(65, np.float32)
        params = [embed, pos_emb, W1, b1, W2, b2]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        t = 0

        best_val_acc_cfg = -1.0
        best_params_cfg = None

        for epoch in range(epochs):
            order = rng.permutation(len(train_X))
            for s in range(0, len(train_X), batch):
                idx = order[s:s + batch]
                x_batch = train_X[idx]
                y_batch = train_y[idx]
                B = x_batch.shape[0]

                emb = embed[x_batch] + pos_emb          # (B, 16, E)
                summed = emb.sum(axis=1)                # (B, E)
                hidden = summed @ W1 + b1               # (B, H)
                hidden_relu = np.maximum(hidden, 0)
                logits = hidden_relu @ W2 + b2          # (B, 65)

                logits_max = logits.max(axis=1, keepdims=True)
                exp_logits = np.exp(logits - logits_max)
                probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)

                grad_logits = probs
                grad_logits[np.arange(B), y_batch] -= 1.0
                grad_logits /= B

                grad_W2 = hidden_relu.T @ grad_logits + l2 * W2
                grad_b2 = grad_logits.sum(axis=0)
                grad_hidden_relu = grad_logits @ W2.T
                grad_hidden = grad_hidden_relu * (hidden > 0)
                grad_W1 = summed.T @ grad_hidden + l2 * W1
                grad_b1 = grad_hidden.sum(axis=0)
                grad_summed = grad_hidden @ W1.T

                grad_emb = np.repeat(grad_summed[:, None, :], 16, axis=1)
                grad_embed = np.zeros_like(embed)
                grad_pos_emb = np.zeros_like(pos_emb)
                for b in range(B):
                    for j in range(16):
                        c = x_batch[b, j]
                        if c != 255:
                            grad_embed[c] += grad_emb[b, j]
                        grad_pos_emb[j] += grad_emb[b, j]

                grads = [grad_embed, grad_pos_emb, grad_W1, grad_b1, grad_W2, grad_b2]
                t += 1
                for i, (p, gr) in enumerate(zip(params, grads)):
                    m[i] = 0.9 * m[i] + 0.1 * gr
                    v[i] = 0.999 * v[i] + 0.001 * gr * gr
                    m_hat = m[i] / (1 - 0.9 ** t)
                    v_hat = v[i] / (1 - 0.999 ** t)
                    p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

            # validation
            val_emb = embed[val_X] + pos_emb
            val_summed = val_emb.sum(axis=1)
            val_hidden = val_summed @ W1 + b1
            val_hidden_relu = np.maximum(val_hidden, 0)
            val_logits = val_hidden_relu @ W2 + b2
            val_pred = val_logits.argmax(axis=1)
            val_acc = (val_pred == val_y).mean()
            if val_acc > best_val_acc_cfg:
                best_val_acc_cfg = val_acc
                best_params_cfg = [p.copy() for p in params]

        if best_val_acc_cfg > best_val_acc:
            best_val_acc = best_val_acc_cfg
            best_params = best_params_cfg
            best_cfg = cfg

    # retrain on full data with best config
    cfg = best_cfg
    E, H, lr, epochs, batch, l2 = cfg["E"], cfg["H"], cfg["lr"], cfg["epochs"], cfg["batch"], cfg["l2"]
    embed, pos_emb, W1, b1, W2, b2 = best_params
    m = [np.zeros_like(p) for p in best_params]
    v = [np.zeros_like(p) for p in best_params]
    t = 0

    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            x_batch = X[idx]
            y_batch = y[idx]
            B = x_batch.shape[0]

            emb = embed[x_batch] + pos_emb
            summed = emb.sum(axis=1)
            hidden = summed @ W1 + b1
            hidden_relu = np.maximum(hidden, 0)
            logits = hidden_relu @ W2 + b2

            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)

            grad_logits = probs
            grad_logits[np.arange(B), y_batch] -= 1.0
            grad_logits /= B

            grad_W2 = hidden_relu.T @ grad_logits + l2 * W2
            grad_b2 = grad_logits.sum(axis=0)
            grad_hidden_relu = grad_logits @ W2.T
            grad_hidden = grad_hidden_relu * (hidden > 0)
            grad_W1 = summed.T @ grad_hidden + l2 * W1
            grad_b1 = grad_hidden.sum(axis=0)
            grad_summed = grad_hidden @ W1.T

            grad_emb = np.repeat(grad_summed[:, None, :], 16, axis=1)
            grad_embed = np.zeros_like(embed)
            grad_pos_emb = np.zeros_like(pos_emb)
            for b in range(B):
                for j in range(16):
                    c = x_batch[b, j]
                    if c != 255:
                        grad_embed[c] += grad_emb[b, j]
                    grad_pos_emb[j] += grad_emb[b, j]

            grads = [grad_embed, grad_pos_emb, grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip([embed, pos_emb, W1, b1, W2, b2], grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights.bin
    magic = 0x4C424D53  # "SBML"
    d = 16
    V = 65
    C = 65
    out = struct.pack("<iiiiii", magic, d, V, E, H, C)
    out += byte_to_class.tobytes()
    out += embed.astype("<f4").tobytes()
    out += pos_emb.astype("<f4").tobytes()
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 24 || hd[0] != 0x4C424D53) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], V = hd[2], E = hd[3], H = hd[4], C = hd[5];
    if (d != 16 || V != 65 || C != 65 || H <= 0 || E <= 0) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 24 + 256 + (long)V * E * 4 + (long)d * E * 4 + (long)E * H * 4 + (long)H * 4 + (long)H * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *byte_to_class = wbuf + 24;
    float *embed = (float *)(wbuf + 24 + 256);
    float *pos_emb = embed + (long)V * E;
    float *W1 = pos_emb + (long)d * E;
    float *b1 = W1 + (long)E * H;
    float *W2 = b1 + H;
    float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *summed = malloc(sizeof(float) * E);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int e = 0; e < E; e++) summed[e] = 0.0f;
        for (int j = 0; j < d; j++) {
            unsigned char b = xi[j];
            int cls = byte_to_class[b];
            if (cls == 255) continue;
            const float *emb = embed + (long)cls * E;
            const float *pemb = pos_emb + (long)j * E;
            for (int e = 0; e < E; e++) summed[e] += emb[e] + pemb[e];
        }
        for (int h = 0; h < H; h++) {
            float acc = b1[h];
            for (int e = 0; e < E; e++) acc += summed[e] * W1[(long)e * H + h];
            hidden[h] = acc > 0.0f ? acc : 0.0f;
        }
        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            for (int h = 0; h < H; h++) acc += hidden[h] * W2[(long)h * C + c];
            logits[c] = acc;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```