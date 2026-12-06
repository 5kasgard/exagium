```hypothesis
Family: label-mlp256 (positional embedding MLP with 256-d hidden layer). The 16-byte context is embedded per position (16×256×256), summed, passed through ReLU and a linear layer to 65 classes. Wider than label-mlp16's bottleneck (16), it captures nonlinear n-gram interactions without severe compression, and positional embeddings generalize better than Kneser-Ney's discrete counts on 24K samples. If dev accuracy ≤ 0.45, the model lacks capacity or data to beat smoothed n-grams.
```
```python
import json, math, struct, sys
import numpy as np

H = 256
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 128
MAX_EPOCHS = 100
LABEL_SMOOTH = 0.1
VAL_FRAC = 0.2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_cross_entropy_grad(logits, y, smooth=0.0):
    B, C = logits.shape
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits, dtype=np.float32)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    if smooth > 0:
        probs = probs * (1 - smooth) + smooth / C
    grad = probs.copy()
    grad[np.arange(B), y] -= 1.0
    grad /= B
    return grad.astype(np.float32)

def accuracy(logits, y):
    return (logits.argmax(axis=1) == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    n_val = int(n * VAL_FRAC)
    n_train = n - n_val
    X_train, y_train = X[:n_train], y[:n_train]
    X_val, y_val = X[n_train:], y[n_train:]
    
    rng = np.random.default_rng(SEED)
    
    T = rng.normal(0, 0.01, size=(d, 256, H)).astype(np.float32)
    b1 = np.zeros(H, dtype=np.float32)
    W2 = rng.normal(0, math.sqrt(2.0 / H), size=(H, C)).astype(np.float32)
    b2 = np.zeros(C, dtype=np.float32)
    
    params = [T, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    beta1, beta2 = 0.9, 0.999
    eps = 1e-8
    
    best_val_acc = -1.0
    best_epoch = 0
    best_params = None
    
    def forward(X_batch):
        B = X_batch.shape[0]
        acc = np.tile(b1, (B, 1))
        for j in range(d):
            acc += T[j, X_batch[:, j], :]
        hidden = np.maximum(acc, 0, dtype=np.float32)
        logits = hidden @ W2 + b2
        return logits, hidden
    
    def backward(X_batch, y_batch, hidden, grad_logits):
        B = X_batch.shape[0]
        grad_W2 = hidden.T @ grad_logits + L2 * W2
        grad_b2 = grad_logits.sum(axis=0)
        grad_hidden = grad_logits @ W2.T
        grad_hidden *= (hidden > 0).astype(np.float32)
        grad_b1 = grad_hidden.sum(axis=0)
        grad_T = np.zeros_like(T)
        for j in range(d):
            np.add.at(grad_T[j], X_batch[:, j], grad_hidden)
        grad_T += L2 * T
        return [grad_T, grad_b1, grad_W2, grad_b2]
    
    for epoch in range(1, MAX_EPOCHS + 1):
        order = rng.permutation(n_train)
        for s in range(0, n_train, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X_train[idx], y_train[idx]
            logits, hidden = forward(Xb)
            grad_logits = softmax_cross_entropy_grad(logits, yb, LABEL_SMOOTH)
            grads = backward(Xb, yb, hidden, grad_logits)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= beta1; m += (1 - beta1) * gr
                v *= beta2; v += (1 - beta2) * gr * gr
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)
        
        val_logits, _ = forward(X_val)
        val_acc = accuracy(val_logits, y_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_params = [p.copy() for p in params]
        print(f"epoch {epoch}: val_acc={val_acc:.4f}, best={best_val_acc:.4f} at {best_epoch}", file=sys.stderr)
    
    print(f"Best epoch: {best_epoch}, val_acc: {best_val_acc:.4f}", file=sys.stderr)
    
    if best_epoch > 0:
        rng = np.random.default_rng(SEED)
        T = rng.normal(0, 0.01, size=(d, 256, H)).astype(np.float32)
        b1 = np.zeros(H, dtype=np.float32)
        W2 = rng.normal(0, math.sqrt(2.0 / H), size=(H, C)).astype(np.float32)
        b2 = np.zeros(C, dtype=np.float32)
        params = [T, b1, W2, b2]
        state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
        t = 0
        
        for epoch in range(1, best_epoch + 1):
            order = rng.permutation(n)
            for s in range(0, n, BATCH):
                idx = order[s:s + BATCH]
                Xb, yb = X[idx], y[idx]
                logits, hidden = forward(Xb)
                grad_logits = softmax_cross_entropy_grad(logits, yb, LABEL_SMOOTH)
                grads = backward(Xb, yb, hidden, grad_logits)
                t += 1
                for i, (p, gr) in enumerate(zip(params, grads)):
                    m, v = state[i]
                    m *= beta1; m += (1 - beta1) * gr
                    v *= beta2; v += (1 - beta2) * gr * gr
                    m_hat = m / (1 - beta1 ** t)
                    v_hat = v / (1 - beta2 ** t)
                    p -= LR * m_hat / (np.sqrt(v_hat) + eps)
            print(f"retrain epoch {epoch}", file=sys.stderr)
    else:
        params = best_params
    
    T, b1, W2, b2 = params
    
    magic = 0x4D4C5031
    out = struct.pack("<4i", magic, d, H, C)
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-mlp256 inference: ./infer weights.bin in.rec N
 * Weights format: int32 magic=0x4D4C5031, d, H, C;
 * float32 T[d][256][H], b1[H], W2[H][C], b2[C].
 * Input: records of d bytes. Output: records of 1 byte (class index). */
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
    if (nw < 16 || hd[0] != 0x4D4C5031) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 16 || C != 65 || H != 256) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 16 + 4L * ((long)d * 256 * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }
    
    const float *T = (const float *)(hd + 4);
    const float *b1 = T + (long)d * 256 * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * H);
    float *hidden = malloc(sizeof(float) * H);
    float *scores = malloc(sizeof(float) * C);
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memcpy(acc, b1, H * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * H;
            for (int h = 0; h < H; h++) acc[h] += t[h];
        }
        for (int h = 0; h < H; h++) hidden[h] = acc[h] > 0.0f ? acc[h] : 0.0f;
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