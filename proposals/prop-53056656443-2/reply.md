```hypothesis
Family: anodct (DCT features + tiny MLP for anomaly detection).
Why: Input windows are quantized noisy sinusoids; DCT concentrates sinusoidal energy in few coefficients.
Anomalies (spike, level shift, freq change) perturb specific DCT coefficients detectably.
A small MLP on 16 DCT features is fast (table-lookup inference) and expressive.
Failure: If dev accuracy <= label-linear's 0.9695 or inference cost > 2x label-linear.
```
```python
import json, math, struct, sys
import numpy as np

K_CHOICES = [8, 16, 24, 32]
H_CHOICES = [0, 16, 32, 64]
LR_CHOICES = [1e-3, 3e-3, 1e-2]
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
SEED = 1
VAL_FRACTION = 0.2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_dct_basis(N, K):
    n = np.arange(N) + 0.5
    k = np.arange(K).reshape(-1, 1)
    basis = np.cos(np.pi * k * n / N)
    scale = np.ones(K)
    scale[0] = np.sqrt(1.0 / N)
    scale[1:] = np.sqrt(2.0 / N)
    return (basis * scale[:, None]).astype(np.float32)

def extract_dct_features(X_bytes, dct_basis, K):
    X_sig = (X_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0
    return X_sig @ dct_basis.T

def train_mlp(Z, y, K, H, C, rng, lr, l2, batch, max_epochs, samples):
    n = Z.shape[0]
    if H:
        W1 = (rng.uniform(-1, 1, (K, H)) * math.sqrt(6.0 / K)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [W1, b1, W2, b2]
    else:
        W1 = np.zeros((K, C), np.float32)
        b1 = np.zeros(C, np.float32)
        params = [W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(max_epochs, math.ceil(samples / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            z, yy = Z[idx], y[idx]
            if H:
                a = z @ W1 + b1
                h = np.maximum(a, 0)
                logits = h @ W2 + b2
            else:
                logits = z @ W1 + b1
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            if H:
                gh = (g @ W2.T) * (a > 0)
                grads = [z.T @ gh + l2 * W1, gh.sum(0), h.T @ g + l2 * W2, g.sum(0)]
            else:
                grads = [z.T @ g + l2 * W1, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params

def eval_accuracy(Z, y, params, H, C):
    if H:
        W1, b1, W2, b2 = params
        a = Z @ W1 + b1
        h = np.maximum(a, 0)
        logits = h @ W2 + b2
    else:
        W1, b1 = params
        logits = Z @ W1 + b1
    preds = logits.argmax(axis=1)
    return (preds == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]
    val_size = int(n * VAL_FRACTION)
    train_size = n - val_size
    X_train, X_val = X_bytes[:train_size], X_bytes[train_size:]
    y_train, y_val = y[:train_size], y[train_size:]
    rng = np.random.default_rng(SEED)
    best_acc = -1
    best_params = None
    best_K = best_H = best_lr = None
    best_dct_basis = best_mu = best_sd = None
    for K in K_CHOICES:
        dct_basis = compute_dct_basis(d, K)
        Z_train = extract_dct_features(X_train, dct_basis, K)
        Z_val = extract_dct_features(X_val, dct_basis, K)
        mu = Z_train.mean(axis=0)
        sd = Z_train.std(axis=0)
        sd[sd == 0] = 1.0
        Z_train_norm = (Z_train - mu) / sd
        Z_val_norm = (Z_val - mu) / sd
        for H in H_CHOICES:
            for lr in LR_CHOICES:
                params = train_mlp(Z_train_norm, y_train, K, H, C, rng, lr, L2, BATCH, MAX_EPOCHS, SAMPLES)
                acc = eval_accuracy(Z_val_norm, y_val, params, H, C)
                if acc > best_acc:
                    best_acc = acc
                    best_K, best_H, best_lr = K, H, lr
                    best_dct_basis = dct_basis
                    best_params = params
                    best_mu, best_sd = mu, sd
                    print(f"New best: K={K}, H={H}, lr={lr}, val_acc={acc:.4f}", file=sys.stderr)
    print(f"Best: K={best_K}, H={best_H}, lr={best_lr}, val_acc={best_acc:.4f}", file=sys.stderr)
    Z_all = extract_dct_features(X_bytes, best_dct_basis, best_K)
    mu_all = Z_all.mean(axis=0)
    sd_all = Z_all.std(axis=0)
    sd_all[sd_all == 0] = 1.0
    Z_all_norm = (Z_all - mu_all) / sd_all
    final_params = train_mlp(Z_all_norm, y, best_K, best_H, C, rng, best_lr, L2, BATCH, MAX_EPOCHS, SAMPLES)
    byte_vals = np.arange(256, dtype=np.float32)
    sig_vals = (byte_vals / 255.0) * 8.0 - 4.0
    table = np.zeros((d, 256, best_K), dtype=np.float32)
    for pos in range(d):
        for k in range(best_K):
            table[pos, :, k] = sig_vals * best_dct_basis[k, pos]
    table_norm = table / sd_all.reshape(1, 1, -1)
    bias_norm = -mu_all / sd_all
    if best_H:
        W1, b1, W2, b2 = final_params
        b1_adj = b1 + bias_norm @ W1
        params_out = [W1, b1_adj, W2, b2]
    else:
        W1, b1 = final_params
        b1_adj = b1 + bias_norm @ W1
        params_out = [W1, b1_adj]
    magic = 0x414E4F44
    out = struct.pack("<5i", magic, d, best_K, best_H, C)
    out += table_norm.astype("<f4").tobytes()
    out += params_out[0].astype("<f4").tobytes()
    out += params_out[1].astype("<f4").tobytes()
    if best_H:
        out += params_out[2].astype("<f4").tobytes()
        out += params_out[3].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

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
    uint32_t k = buf[*pos] | (buf[*pos + 1] << 8) | (buf[*pos + 2] << 16) | ((uint32_t)buf[*pos + 3] << 24);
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
    if (nw < 20 || hd[0] != 0x414E4F44) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], H = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad weights config\n"); return 3; }
    long expected = 20L + 4L * d * 256 * K;
    if (H) expected += 4L * ((long)K * H + H + (long)H * C + C);
    else expected += 4L * ((long)K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *table = (const float *)(hd + 5);
    const float *W1 = table + (long)d * 256 * K;
    const float *b1 = W1 + (H ? (long)K * H : (long)K * C);
    const float *W2 = b1 + (H ? H : C);
    const float *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * K);
    float *hidden = H ? malloc(sizeof(float) * H) : NULL;
    float *logits = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int kk = 0; kk < K; kk++) feat[kk] = 0.0f;
        for (int j = 0; j < d; j++) {
            const float *t = table + ((long)j * 256 + xi[j]) * K;
            for (int kk = 0; kk < K; kk++) feat[kk] += t[kk];
        }
        if (H) {
            for (int h = 0; h < H; h++) {
                float sum = b1[h];
                for (int kk = 0; kk < K; kk++) sum += feat[kk] * W1[(long)kk * H + h];
                hidden[h] = sum > 0.0f ? sum : 0.0f;
            }
            for (int c = 0; c < C; c++) {
                float sum = b2[c];
                for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
                logits[c] = sum;
            }
        } else {
            for (int c = 0; c < C; c++) {
                float sum = b1[c];
                for (int kk = 0; kk < K; kk++) sum += feat[kk] * W1[(long)kk * C + c];
                logits[c] = sum;
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```