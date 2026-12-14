```hypothesis
We propose "label-embmlp": a two-hidden-layer MLP with learned character embeddings and positional embeddings. The 16-byte context is converted to 65-class indices, each mapped to a 32-dim embedding; positional embeddings (16x32) are added. The concatenated 512-dim vector passes through two ReLU layers (256, 128 units) to 65 logits. This captures character similarities and positional context better than linear tables or n-grams, and should beat Kneser-Ney (0.5157) by learning distributed representations and non-linear interactions. If dev accuracy remains below 0.50, the approach fails to surpass the n-gram baseline.
```
```python
import json, math, struct, sys
import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
E = 32          # embedding dimension
H1 = 256        # first hidden layer size
H2 = 128        # second hidden layer size
LR = 1e-3       # Adam learning rate
L2 = 1e-5       # L2 regularization
BATCH = 64      # minibatch size
MAX_EPOCHS = 50 # max epochs for tuning phase
SEED = 42       # fixed seed for determinism

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    class_chars = card["class_chars"]   # list of 65 single-character strings

    # Build byte->class mapping (0..64)
    byte_to_class = np.zeros(256, dtype=np.uint8)
    for idx, ch in enumerate(class_chars):
        byte_to_class[ord(ch)] = idx

    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    # Convert input bytes to class indices
    X = byte_to_class[X_bytes]  # shape (N, 16), values 0..64

    N = X.shape[0]
    split = int(0.8 * N)  # tuning split: last 20%
    idx = np.arange(N)
    rng = np.random.default_rng(SEED)

    # --- Phase 1: train on 80%, validate on 20% to pick best epoch ---
    train_idx, val_idx = idx[:split], idx[split:]
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]
    n_train = X_train.shape[0]

    def init_params():
        emb = rng.normal(0, 0.01, (65, E)).astype(np.float32)
        pos_emb = rng.normal(0, 0.01, (16, E)).astype(np.float32)
        W1 = (rng.normal(0, math.sqrt(2.0 / (16*E)), (16*E, H1))).astype(np.float32)
        b1 = np.zeros(H1, np.float32)
        W2 = (rng.normal(0, math.sqrt(2.0 / H1), (H1, H2))).astype(np.float32)
        b2 = np.zeros(H2, np.float32)
        W3 = (rng.normal(0, math.sqrt(2.0 / H2), (H2, C))).astype(np.float32)
        b3 = np.zeros(C, np.float32)
        return [emb, pos_emb, W1, b1, W2, b2, W3, b3]

    def forward(params, Xb):
        emb, pos_emb, W1, b1, W2, b2, W3, b3 = params
        B = Xb.shape[0]
        # (B,16,E)
        x = emb[Xb] + pos_emb[np.newaxis, :, :]
        x = x.reshape(B, -1)  # (B, 16*E)
        h1_pre = x @ W1 + b1
        h1 = np.maximum(h1_pre, 0)
        h2_pre = h1 @ W2 + b2
        h2 = np.maximum(h2_pre, 0)
        logits = h2 @ W3 + b3
        return logits, (h1_pre, h1, h2_pre, h2, x)

    def loss_and_grad(params, cache, Xb, yb):
        emb, pos_emb, W1, b1, W2, b2, W3, b3 = params
        h1_pre, h1, h2_pre, h2, x = cache
        B = Xb.shape[0]
        logits = h2 @ W3 + b3
        # Softmax + cross-entropy gradient
        max_logits = np.max(logits, axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
        dlogits = probs
        dlogits[np.arange(B), yb] -= 1
        dlogits /= B

        # Output layer
        dW3 = h2.T @ dlogits + 2*L2*W3
        db3 = np.sum(dlogits, axis=0)
        dh2 = dlogits @ W3.T
        dh2[h2_pre <= 0] = 0

        # Second hidden layer
        dW2 = h1.T @ dh2 + 2*L2*W2
        db2 = np.sum(dh2, axis=0)
        dh1 = dh2 @ W2.T
        dh1[h1_pre <= 0] = 0

        # First hidden layer
        dW1 = x.T @ dh1 + 2*L2*W1
        db1 = np.sum(dh1, axis=0)
        dx = dh1 @ W1.T  # (B, 16*E)
        dx = dx.reshape(B, 16, E)

        # Positional embedding gradient
        dpos_emb = np.sum(dx, axis=0) + 2*L2*pos_emb
        # Embedding gradient (scatter-add)
        demb = np.zeros_like(emb)
        for p in range(16):
            np.add.at(demb, Xb[:, p], dx[:, p, :])
        demb += 2*L2*emb

        return [demb, dpos_emb, dW1, db1, dW2, db2, dW3, db3]

    def accuracy(params, Xd, yd):
        logits, _ = forward(params, Xd)
        pred = np.argmax(logits, axis=1)
        return np.mean(pred == yd)

    def train_loop(params, Xtr, ytr, epochs):
        # Adam state
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        t = 0
        for ep in range(epochs):
            order = rng.permutation(len(Xtr))
            for s in range(0, len(Xtr), BATCH):
                idx = order[s:s+BATCH]
                Xb, yb = Xtr[idx], ytr[idx]
                logits, cache = forward(params, Xb)
                grads = loss_and_grad(params, cache, Xb, yb)
                t += 1
                for i, (p, g) in enumerate(zip(params, grads)):
                    m[i] = 0.9*m[i] + 0.1*g
                    v[i] = 0.999*v[i] + 0.001*g*g
                    m_hat = m[i] / (1 - 0.9**t)
                    v_hat = v[i] / (1 - 0.999**t)
                    p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        return params

    # Phase 1
    params = init_params()
    best_val_acc = -1.0
    best_epoch = 0
    for ep in range(1, MAX_EPOCHS+1):
        params = train_loop(params, X_train, y_train, 1)
        val_acc = accuracy(params, X_val, y_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = ep

    # Phase 2: retrain on full data for best_epoch epochs
    params = init_params()
    params = train_loop(params, X, y, best_epoch)

    # --- Export weights ---
    emb, pos_emb, W1, b1, W2, b2, W3, b3 = params
    # Precompute T[p][c] = (emb[c] + pos_emb[p]) @ W1  -> shape (16, 65, H1)
    T = np.zeros((16, 65, H1), dtype=np.float32)
    for p in range(16):
        for c in range(65):
            T[p, c] = (emb[c] + pos_emb[p]) @ W1

    # Pack weights.bin
    # Header: magic, d, E, H1, H2, C (6 int32)
    magic = 0x454D424D  # 'EMBM'
    header = struct.pack("<6i", magic, d, E, H1, H2, C)
    # byte_to_class mapping (256 uint8)
    mapping_bytes = byte_to_class.tobytes()
    # T (16*65*H1 floats), b1 (H1), W2 (H1*H2), b2 (H2), W3 (H2*C), b3 (C)
    body = (T.astype("<f4").tobytes() +
            b1.astype("<f4").tobytes() +
            W2.astype("<f4").tobytes() +
            b2.astype("<f4").tobytes() +
            W3.astype("<f4").tobytes() +
            b3.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + mapping_bytes + body)

if __name__ == "__main__":
    main()
```
```c
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    unsigned char *w = slurp(argv[1], &nw);
    if (nw < 24) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hd = (int32_t*)w;
    if (hd[0] != 0x454D424D) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], E = hd[2], H1 = hd[3], H2 = hd[4], C = hd[5];
    if (d != 16 || C != 65) { fprintf(stderr, "unexpected dimensions\n"); return 3; }

    // byte_to_class mapping (256 bytes) starts at offset 24
    unsigned char *byte_to_class = w + 24;
    // T starts after mapping
    float *T = (float*)(w + 24 + 256);
    float *b1 = T + 16*65*H1;
    float *W2 = b1 + H1;
    float *b2 = W2 + (long)H1*H2;
    float *W3 = b2 + H2;
    float *b3 = W3 + (long)H2*C;
    // Validate file size
    long expected = 24 + 256 + 4L*(16*65*H1 + H1 + (long)H1*H2 + H2 + (long)H2*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float)*H1);
    float *h2 = malloc(sizeof(float)*H2);
    float *logits = malloc(sizeof(float)*C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // First layer: acc = b1 + sum_p T[p][class][:]
        memcpy(acc, b1, H1*sizeof(float));
        for (int p = 0; p < d; p++) {
            int c = byte_to_class[xi[p]];
            const float *tp = T + ((p*65 + c)*H1);
            for (int h = 0; h < H1; h++) acc[h] += tp[h];
        }
        // ReLU
        for (int h = 0; h < H1; h++) if (acc[h] < 0) acc[h] = 0.0f;

        // Second layer
        for (int j = 0; j < H2; j++) {
            float sum = b2[j];
            for (int h = 0; h < H1; h++) sum += acc[h] * W2[(long)h*H2 + j];
            h2[j] = sum > 0 ? sum : 0.0f;
        }

        // Output layer
        for (int c = 0; c < C; c++) {
            float sum = b3[c];
            for (int j = 0; j < H2; j++) sum += h2[j] * W3[(long)j*C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```