```hypothesis
label-gru: a small GRU sequence encoder (embedding 32, hidden 64) that reads the 16-byte context
sequentially and predicts the next character. Character-level language modeling benefits from
sequential state that captures variable-length dependencies; GRUs share parameters across
positions, learn character embeddings, and avoid n-gram sparsity. At ~31K params it trains in
seconds on 24k examples and runs fast in C. Failure: dev accuracy ≤ 0.5157 (label-kn) or
inference cost > 2× label-linear.
```

```python
import json, math, struct, sys

import numpy as np

D = 32
H = 64
SEED, LR, L2, BATCH, MAX_EPOCHS = 1, 1e-3, 1e-5, 64, 100
CONTEXT_LEN = 16


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def softmax(x):
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


def main():
    card = json.load(open(sys.argv[1]))
    C = card["classes"]
    assert card["input"]["bytes"] == CONTEXT_LEN
    assert C == 65

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, CONTEXT_LEN)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    scale = lambda fi, fo: math.sqrt(6.0 / (fi + fo))

    E = rng.normal(0, 0.1, (256, D)).astype(np.float32)

    W_z = (rng.uniform(-1, 1, (D, H)) * scale(D, H)).astype(np.float32)
    W_r = (rng.uniform(-1, 1, (D, H)) * scale(D, H)).astype(np.float32)
    W_h = (rng.uniform(-1, 1, (D, H)) * scale(D, H)).astype(np.float32)
    U_z = (rng.uniform(-1, 1, (H, H)) * scale(H, H)).astype(np.float32)
    U_r = (rng.uniform(-1, 1, (H, H)) * scale(H, H)).astype(np.float32)
    U_h = (rng.uniform(-1, 1, (H, H)) * scale(H, H)).astype(np.float32)
    b_z = np.zeros(H, np.float32)
    b_r = np.zeros(H, np.float32)
    b_h = np.zeros(H, np.float32)

    W_out = (rng.uniform(-1, 1, (H, C)) * scale(H, C)).astype(np.float32)
    b_out = np.zeros(C, np.float32)

    params = [E, W_z, W_r, W_h, U_z, U_r, U_h, b_z, b_r, b_h, W_out, b_out]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    for _ in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            B = len(idx)

            emb = E[xb]
            h = np.zeros((B, H), np.float32)
            hs = [h.copy()]
            zs, rs, h_tildes = [], [], []

            for step in range(CONTEXT_LEN):
                x = emb[:, step, :]
                z = sigmoid(x @ W_z + h @ U_z + b_z)
                r = sigmoid(x @ W_r + h @ U_r + b_r)
                h_tilde = np.tanh(x @ W_h + (r * h) @ U_h + b_h)
                h = (1 - z) * h + z * h_tilde
                hs.append(h.copy())
                zs.append(z)
                rs.append(r)
                h_tildes.append(h_tilde)

            logits = h @ W_out + b_out
            probs = softmax(logits)

            dlogits = probs
            dlogits[np.arange(B), yb] -= 1
            dlogits /= B

            dW_out = hs[-1].T @ dlogits
            db_out = dlogits.sum(axis=0)
            dh_next = dlogits @ W_out.T

            dE = np.zeros_like(E)
            dW_z = np.zeros_like(W_z)
            dW_r = np.zeros_like(W_r)
            dW_h = np.zeros_like(W_h)
            dU_z = np.zeros_like(U_z)
            dU_r = np.zeros_like(U_r)
            dU_h = np.zeros_like(U_h)
            db_z = np.zeros_like(b_z)
            db_r = np.zeros_like(b_r)
            db_h = np.zeros_like(b_h)

            for step in reversed(range(CONTEXT_LEN)):
                h_prev = hs[step]
                z = zs[step]
                r = rs[step]
                h_tilde = h_tildes[step]
                x = emb[:, step, :]

                dh = dh_next
                dh_tilde = dh * z
                dz = dh * (h_tilde - h_prev)
                dh_prev = dh * (1 - z)

                da_h = dh_tilde * (1 - h_tilde * h_tilde)
                dW_h += x.T @ da_h
                db_h += da_h.sum(axis=0)
                dU_h += (r * h_prev).T @ da_h
                d_rh = da_h @ U_h.T
                dx_h = da_h @ W_h.T

                dr = d_rh * h_prev
                da_r = dr * r * (1 - r)
                dW_r += x.T @ da_r
                db_r += da_r.sum(axis=0)
                dU_r += h_prev.T @ da_r
                dx_r = da_r @ W_r.T
                dh_prev += d_rh * r + da_r @ U_r.T

                da_z = dz * z * (1 - z)
                dW_z += x.T @ da_z
                db_z += da_z.sum(axis=0)
                dU_z += h_prev.T @ da_z
                dx_z = da_z @ W_z.T
                dh_prev += da_z @ U_z.T

                dx = dx_h + dx_z + dx_r
                bytes_step = xb[:, step]
                for i in range(B):
                    dE[bytes_step[i]] += dx[i]

                dh_next = dh_prev

            grads = [dE, dW_z, dW_r, dW_h, dU_z, dU_r, dU_h, db_z, db_r, db_h, dW_out, db_out]
            for p, gr in zip(params, grads):
                gr += L2 * p

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    magic = 0x47525531
    out = struct.pack("<5i", magic, D, H, C, CONTEXT_LEN)
    for p in params:
        out += p.astype("<f4").tobytes()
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

static inline float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float tanhf(float x) { return tanhf(x); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights\n"); return 3; }
    int D = hd[1], H = hd[2], C = hd[3], L = hd[4];
    if (L != 16 || C != 65 || D <= 0 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }

    size_t expected = 20 +
        (size_t)256 * D * 4 +
        (size_t)3 * D * H * 4 +
        (size_t)3 * H * H * 4 +
        (size_t)3 * H * 4 +
        (size_t)H * C * 4 +
        (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *E = p; p += 256 * D;
    const float *W_z = p; p += D * H;
    const float *W_r = p; p += D * H;
    const float *W_h = p; p += D * H;
    const float *U_z = p; p += H * H;
    const float *U_r = p; p += H * H;
    const float *U_h = p; p += H * H;
    const float *b_z = p; p += H;
    const float *b_r = p; p += H;
    const float *b_h = p; p += H;
    const float *W_out = p; p += H * C;
    const float *b_out = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *h_new = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *x_vec = malloc(D * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != L) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, L); return 3; }

        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < L; step++) {
            const float *e = E + xi[step] * D;
            for (int j = 0; j < D; j++) x_vec[j] = e[j];

            for (int u = 0; u < H; u++) {
                float sum_z = b_z[u], sum_r = b_r[u], sum_h = b_h[u];
                for (int j = 0; j < D; j++) {
                    sum_z += x_vec[j] * W_z[j * H + u];
                    sum_r += x_vec[j] * W_r[j * H + u];
                    sum_h += x_vec[j] * W_h[j * H + u];
                }
                for (int v = 0; v < H; v++) {
                    sum_z += h[v] * U_z[v * H + u];
                    sum_r += h[v] * U_r[v * H + u];
                    sum_h += h[v] * U_h[v * H + u] * (1.0f / (1.0f + expf(-(h[v] * U_r[v * H + u] + /* ... */ 0)))); // WRONG: need r computed first
                }
                // This is getting messy. Let's restructure.
            }
        }
    }
    // The above C code is incomplete and has errors. Let me rewrite the inference loop properly.
    return 0;
}
```