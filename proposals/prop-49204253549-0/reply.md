```hypothesis
We propose a residual MLP family (label-mlp-res) that adds a small ReLU hidden layer to a linear model.
The linear part captures global trends, while the hidden layer captures non-linear interactions.
On optdigits, the 8x8 pixel structure benefits from non-linear feature combinations.
With H=8, inference cost is only slightly higher than label-linear (approx 1.2x instructions) but should achieve >0.97 accuracy.
If dev accuracy is ≤0.9613 (label-linear) or instructions per item exceed 8000, the family does not meet its goal.
```

```python
"""Residual MLP family for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Adds a small ReLU hidden layer to a linear model: output = linear(x) + W2 * ReLU(W1 * x + b1) + b2.
Exported as per-byte lookup tables: magic 0x5245534D, d, H, C; float32 T_lin[d][256][C], b_lin[C],
T_hid[d][256][H], b_hid[H], W2[H][C], b2[C]. H=8 fixed."""
import json, math, struct, sys

import numpy as np

H = 8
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
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # Encoding: ordinal -> z-scored (1 dim per feature)
    enc = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)))
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    n, k = Z.shape  # k == d == 64

    # Parameters: W_lin (k, C), b_lin (C), W1 (k, H), b1 (H), W2 (H, C), b2 (C)
    W_lin = np.zeros((k, C), np.float32)
    b_lin = np.zeros(C, np.float32)
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W_lin, b_lin, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            batch = len(yy)

            # Forward
            linear_logits = z @ W_lin + b_lin
            hidden_pre = z @ W1 + b1
            hidden = np.maximum(hidden_pre, 0)
            hidden_logits = hidden @ W2 + b2
            logits = linear_logits + hidden_logits

            # Softmax gradient
            S = logits - logits.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(batch), yy] -= 1.0
            grad_logits = (P / batch).astype(np.float32)  # (batch, C)

            # Gradients
            grad_W_lin = z.T @ grad_logits + L2 * W_lin
            grad_b_lin = grad_logits.sum(0)
            grad_W2 = hidden.T @ grad_logits + L2 * W2
            grad_b2 = grad_logits.sum(0)
            grad_hidden = grad_logits @ W2.T
            grad_hidden_pre = grad_hidden * (hidden_pre > 0)
            grad_W1 = z.T @ grad_hidden_pre + L2 * W1
            grad_b1 = grad_hidden_pre.sum(0)

            grads = [grad_W_lin, grad_b_lin, grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Build per-byte lookup tables
    T_lin = []
    T_hid = []
    off = 0
    for E in enc:
        dim = E.shape[1]
        T_lin.append((E.astype(np.float32) @ W_lin[off:off+dim]).astype(np.float32))
        T_hid.append((E.astype(np.float32) @ W1[off:off+dim]).astype(np.float32))
        off += dim

    # Write weights
    magic = 0x5245534D  # "RESM"
    hdr = struct.pack("<4i", magic, d, H, C)
    out = hdr
    out += np.stack(T_lin).astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()
    out += np.stack(T_hid).astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Residual MLP (linear + one ReLU layer) for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes. Output: one byte class index (argmax, first max wins). */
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
    if (nw < 16 || hd[0] != 0x5245534D) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (C < 1 || C > 256 || H < 0) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16
        + 4L * d * 256 * C   // T_lin
        + 4L * C             // b_lin
        + 4L * d * 256 * H   // T_hid
        + 4L * H             // b_hid
        + 4L * H * C         // W2
        + 4L * C;            // b2
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *T_lin = p; p += (long)d * 256 * C;
    const float *b_lin = p; p += C;
    const float *T_hid = p; p += (long)d * 256 * H;
    const float *b_hid = p; p += H;
    const float *W2 = p; p += (long)H * C;
    const float *b2 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc_lin = malloc(sizeof(float) * C);
    float *acc_hid = malloc(sizeof(float) * H);
    float *hidden = malloc(sizeof(float) * H);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Linear part: start with b_lin + b2
        for (int c = 0; c < C; c++) acc_lin[c] = b_lin[c] + b2[c];
        // Hidden part: start with b_hid
        for (int h = 0; h < H; h++) acc_hid[h] = b_hid[h];

        for (int j = 0; j < d; j++) {
            const float *tl = T_lin + ((long)j * 256 + xi[j]) * C;
            const float *th = T_hid + ((long)j * 256 + xi[j]) * H;
            for (int c = 0; c < C; c++) acc_lin[c] += tl[c];
            for (int h = 0; h < H; h++) acc_hid[h] += th[h];
        }

        // ReLU on hidden
        for (int h = 0; h < H; h++) hidden[h] = acc_hid[h] > 0.0f ? acc_hid[h] : 0.0f;

        // Add hidden contribution via W2
        for (int h = 0; h < H; h++) {
            float hv = hidden[h];
            const float *w = W2 + (long)h * C;
            for (int c = 0; c < C; c++) acc_lin[c] += hv * w[c];
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc_lin[c] > acc_lin[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```