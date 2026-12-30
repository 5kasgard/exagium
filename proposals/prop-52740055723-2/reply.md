```hypothesis
Family: label-linear-mlp (linear model plus one-hidden-layer MLP with residual connection). 
Why: Linear models are fast but limited; MLPs capture non-linearities. Adding their logits (residual) often improves accuracy with minimal extra compute. 
Failure: If dev accuracy ≤0.9791 or instructions/item ≥41743, it does not beat label-gbdt.
```

```python
import json, math, struct, sys

import numpy as np

H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # Build encodings
    enc = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals))); E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    n, K = Z.shape

    # Parameters
    W_lin = (rng.normal(0, math.sqrt(2.0 / K), (K, C))).astype(np.float32)
    b_lin = np.zeros(C, np.float32)
    W1_mlp = (rng.uniform(-1, 1, (K, H)) * math.sqrt(6.0 / K)).astype(np.float32)
    b1_mlp = np.zeros(H, np.float32)
    W2_mlp = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2_mlp = np.zeros(C, np.float32)

    params = [W_lin, b_lin, W1_mlp, b1_mlp, W2_mlp, b2_mlp]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]

            # Forward
            lin_logits = z @ W_lin + b_lin
            mlp_hidden = np.maximum(z @ W1_mlp + b1_mlp, 0)
            mlp_logits = mlp_hidden @ W2_mlp + b2_mlp
            logits = lin_logits + mlp_logits

            # Backward
            g = softmax_grad(logits, yy)  # (B, C)
            # Linear part
            grad_W_lin = z.T @ g + L2 * W_lin
            grad_b_lin = g.sum(0)
            # MLP part
            g_mlp = g  # (B, C)
            grad_W2_mlp = mlp_hidden.T @ g_mlp + L2 * W2_mlp
            grad_b2_mlp = g_mlp.sum(0)
            g_hidden = g_mlp @ W2_mlp.T
            g_hidden *= (mlp_hidden > 0)
            grad_W1_mlp = z.T @ g_hidden + L2 * W1_mlp
            grad_b1_mlp = g_hidden.sum(0)

            grads = [grad_W_lin, grad_b_lin, grad_W1_mlp, grad_b1_mlp, grad_W2_mlp, grad_b2_mlp]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Build lookup tables
    off = 0
    T_lin_list = []
    T_mlp_list = []
    for E in enc:
        Kj = E.shape[1]
        T_lin_list.append((E.astype(np.float32) @ W_lin[off:off + Kj]).astype(np.float32))
        T_mlp_list.append((E.astype(np.float32) @ W1_mlp[off:off + Kj]).astype(np.float32))
        off += Kj
    T_lin = np.stack(T_lin_list)  # (d, 256, C)
    T_mlp = np.stack(T_mlp_list)  # (d, 256, H)

    d = X.shape[1]
    magic = 0x4C4D4C31  # "LML1"
    out = struct.pack("<4i", magic, d, H, C)
    out += T_lin.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()
    out += T_mlp.astype("<f4").tobytes()
    out += b1_mlp.astype("<f4").tobytes()
    out += W2_mlp.astype("<f4").tobytes()
    out += b2_mlp.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x4C4D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }

    long expected = 16
        + 4L * d * 256 * C          // T_lin
        + 4L * C                    // b_lin
        + 4L * d * 256 * H          // T_mlp
        + 4L * H                    // b1_mlp
        + 4L * H * C                // W2_mlp
        + 4L * C;                   // b2_mlp
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *T_lin = (const float *)(hd + 4);
    const float *b_lin = T_lin + (long)d * 256 * C;
    const float *T_mlp = b_lin + C;
    const float *b1_mlp = T_mlp + (long)d * 256 * H;
    const float *W2_mlp = b1_mlp + H;
    const float *b2_mlp = W2_mlp + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *lin_acc = malloc(sizeof(float) * C);
    float *mlp_acc = malloc(sizeof(float) * H);
    float *mlp_hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memcpy(lin_acc, b_lin, C * sizeof(float));
        memcpy(mlp_acc, b1_mlp, H * sizeof(float));

        for (int j = 0; j < d; j++) {
            const float *tlin = T_lin + ((long)j * 256 + xi[j]) * C;
            const float *tmlp = T_mlp + ((long)j * 256 + xi[j]) * H;
            for (int c = 0; c < C; c++) lin_acc[c] += tlin[c];
            for (int h = 0; h < H; h++) mlp_acc[h] += tmlp[h];
        }

        for (int h = 0; h < H; h++) mlp_hidden[h] = mlp_acc[h] > 0.0f ? mlp_acc[h] : 0.0f;

        for (int c = 0; c < C; c++) {
            float sum = b2_mlp[c];
            for (int h = 0; h < H; h++) sum += mlp_hidden[h] * W2_mlp[(long)h * C + c];
            logits[c] = sum;
        }

        for (int c = 0; c < C; c++) logits[c] += lin_acc[c];

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```