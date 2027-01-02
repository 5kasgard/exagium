```hypothesis
Family: label-gru (GRU with shared byte embeddings). Sequential character modeling needs recurrence to capture variable-length dependencies; a small GRU generalizes better than fixed n-grams and table lookups. If dev accuracy ≤ 0.38 or inference > 200k Ir/item, the model lacks capacity or is too slow.
```
```python
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
E = 32
H = 48


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def main():
    card = json.load(open(sys.argv[1]))
    seq_len = card["input"]["bytes"]
    C = card["classes"]

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, seq_len)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N = X.shape[0]

    rng = np.random.default_rng(SEED)

    def xavier(fan_in, fan_out, shape):
        return (rng.uniform(-1, 1, shape) * math.sqrt(6.0 / (fan_in + fan_out))).astype(np.float32)

    emb = xavier(256, E, (256, E))
    W_z = xavier(E, H, (H, E))
    U_z = xavier(H, H, (H, H))
    b_z = np.zeros(H, np.float32)
    W_r = xavier(E, H, (H, E))
    U_r = xavier(H, H, (H, H))
    b_r = np.zeros(H, np.float32)
    W_h = xavier(E, H, (H, E))
    U_h = xavier(H, H, (H, H))
    b_h = np.zeros(H, np.float32)
    W_out = xavier(H, C, (H, C))
    b_out = np.zeros(C, np.float32)

    params = [emb, W_z, U_z, b_z, W_r, U_r, b_r, W_h, U_h, b_h, W_out, b_out]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / N))

    for _ in range(epochs):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s + BATCH]
            x_batch = X[idx]
            y_batch = y[idx]
            B = len(idx)

            h = np.zeros((B, H), np.float32)
            h_seq = np.zeros((B, seq_len, H), np.float32)
            z_seq = np.zeros((B, seq_len, H), np.float32)
            r_seq = np.zeros((B, seq_len, H), np.float32)
            h_tilde_seq = np.zeros((B, seq_len, H), np.float32)
            x_emb_seq = np.zeros((B, seq_len, E), np.float32)

            for step in range(seq_len):
                x_t = x_batch[:, step]
                x_emb = emb[x_t]
                x_emb_seq[:, step] = x_emb

                z = sigmoid(x_emb @ W_z.T + h @ U_z.T + b_z)
                z_seq[:, step] = z

                r = sigmoid(x_emb @ W_r.T + h @ U_r.T + b_r)
                r_seq[:, step] = r

                h_tilde = np.tanh(x_emb @ W_h.T + (r * h) @ U_h.T + b_h)
                h_tilde_seq[:, step] = h_tilde

                h = (1 - z) * h + z * h_tilde
                h_seq[:, step] = h

            logits = h @ W_out.T + b_out
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)

            grad_logits = probs
            grad_logits[np.arange(B), y_batch] -= 1.0
            grad_logits /= B

            grad_W_out = grad_logits.T @ h + L2 * W_out
            grad_b_out = grad_logits.sum(axis=0)

            grad_h_next = grad_logits @ W_out

            grad_emb = np.zeros_like(emb)
            grad_W_z = np.zeros_like(W_z)
            grad_U_z = np.zeros_like(U_z)
            grad_b_z = np.zeros_like(b_z)
            grad_W_r = np.zeros_like(W_r)
            grad_U_r = np.zeros_like(U_r)
            grad_b_r = np.zeros_like(b_r)
            grad_W_h = np.zeros_like(W_h)
            grad_U_h = np.zeros_like(U_h)
            grad_b_h = np.zeros_like(b_h)

            for step in reversed(range(seq_len)):
                h_t = h_seq[:, step]
                h_prev = h_seq[:, step - 1] if step > 0 else np.zeros((B, H), np.float32)
                z_t = z_seq[:, step]
                r_t = r_seq[:, step]
                h_tilde_t = h_tilde_seq[:, step]
                x_emb_t = x_emb_seq[:, step]
                x_t = x_batch[:, step]

                grad_h = grad_h_next

                grad_h_tilde = grad_h * z_t
                grad_z = grad_h * (h_tilde_t - h_prev)
                grad_h_prev = grad_h * (1 - z_t)

                grad_tanh = grad_h_tilde * (1 - h_tilde_t**2)
                grad_b_h += grad_tanh.sum(axis=0)
                grad_W_h += grad_tanh.T @ x_emb_t
                grad_U_h += grad_tanh.T @ (r_t * h_prev)
                grad_r_times_h_prev = grad_tanh @ U_h

                grad_r = grad_r_times_h_prev * h_prev
                grad_h_prev += grad_r_times_h_prev * r_t

                grad_sigmoid_z = grad_z * z_t * (1 - z_t)
                grad_b_z += grad_sigmoid_z.sum(axis=0)
                grad_W_z += grad_sigmoid_z.T @ x_emb_t
                grad_U_z += grad_sigmoid_z.T @ h_prev
                grad_h_prev += grad_sigmoid_z @ U_z

                grad_sigmoid_r = grad_r * r_t * (1 - r_t)
                grad_b_r += grad_sigmoid_r.sum(axis=0)
                grad_W_r += grad_sigmoid_r.T @ x_emb_t
                grad_U_r += grad_sigmoid_r.T @ h_prev
                grad_h_prev += grad_sigmoid_r @ U_r

                grad_x_emb = grad_sigmoid_z @ W_z + grad_sigmoid_r @ W_r + grad_tanh @ W_h
                for b in range(B):
                    grad_emb[x_t[b]] += grad_x_emb[b]

                grad_h_next = grad_h_prev

            grad_emb += L2 * emb
            grad_W_z += L2 * W_z
            grad_U_z += L2 * U_z
            grad_W_r += L2 * W_r
            grad_U_r += L2 * U_r
            grad_W_h += L2 * W_h
            grad_U_h += L2 * U_h

            t += 1
            grads = [grad_emb, grad_W_z, grad_U_z, grad_b_z, grad_W_r, grad_U_r, grad_b_r,
                     grad_W_h, grad_U_h, grad_b_h, grad_W_out, grad_b_out]
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] *= 0.9
                m[i] += 0.1 * gr
                v[i] *= 0.999
                v[i] += 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9**t)
                v_hat = v[i] / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    out = struct.pack("<5i", 0x47525531, seq_len, E, H, C)
    out += emb.astype("<f4").tobytes()
    out += W_z.astype("<f4").tobytes()
    out += U_z.astype("<f4").tobytes()
    out += b_z.astype("<f4").tobytes()
    out += W_r.astype("<f4").tobytes()
    out += U_r.astype("<f4").tobytes()
    out += b_r.astype("<f4").tobytes()
    out += W_h.astype("<f4").tobytes()
    out += U_h.astype("<f4").tobytes()
    out += b_h.astype("<f4").tobytes()
    out += W_out.astype("<f4").tobytes()
    out += b_out.astype("<f4").tobytes()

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

static inline float sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights\n"); return 3; }
    int seq_len = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (seq_len != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }

    long expected = 20
        + (long)256 * E
        + (long)H * E * 3
        + (long)H * H * 3
        + (long)H * 3
        + (long)H * C
        + (long)C;
    expected *= 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *emb = p; p += 256 * E;
    const float *W_z = p; p += H * E;
    const float *U_z = p; p += H * H;
    const float *b_z = p; p += H;
    const float *W_r = p; p += H * E;
    const float *U_r = p; p += H * H;
    const float *b_r = p; p += H;
    const float *W_h = p; p += H * E;
    const float *U_h = p; p += H * H;
    const float *b_h = p; p += H;
    const float *W_out = p; p += H * C;
    const float *b_out = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *h_new = malloc(H * sizeof(float));
    float *z = malloc(H * sizeof(float));
    float *r = malloc(H * sizeof(float));
    float *h_tilde = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *x_emb = malloc(E * sizeof(float));
    float *tmp_H = malloc(H * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != seq_len) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, seq_len); return 3; }

        memset(h, 0, H * sizeof(float));

        for (int step = 0; step < seq_len; step++) {
            const float *e = emb + xi[step] * E;
            memcpy(x_emb, e, E * sizeof(float));

            for (int j = 0; j < H; j++) {
                float sum = b_z[j];
                const float *wz = W_z + j * E;
                const float *uz = U_z + j * H;
                for (int k2 = 0; k2 < E; k2++) sum += wz[k2] * x_emb[k2];
                for (int k2 = 0; k2 < H; k2++) sum += uz[k2] * h[k2];
                z[j] = sigmoid_f(sum);
            }

            for (int j = 0; j < H; j++) {
                float sum = b_r[j];
                const float *wr = W_r + j * E;
                const float *ur = U_r + j * H;
                for (int k2 = 0; k2 < E; k2++) sum += wr[k2] * x_emb[k2];
                for (int k2 = 0; k2 < H; k2++) sum += ur[k2] * h[k2];
                r[j] = sigmoid_f(sum);
            }

            for (int j = 0; j < H; j++) tmp_H[j] = r[j] * h[j];
            for (int j = 0; j < H; j++) {
                float sum = b_h[j];
                const float *wh = W_h + j * E;
                const float *uh = U_h + j * H;
                for (int k2 = 0; k2 < E; k2++) sum += wh[k2] * x_emb[k2];
                for (int k2 = 0; k2 < H; k2++) sum += uh[k2] * tmp_H[k2];
                h_tilde[j] = tanhf(sum);
            }

            for (int j = 0; j < H; j++) {
                h_new[j] = (1.0f - z[j]) * h[j] + z[j] * h_tilde[j];
            }
            memcpy(h, h_new, H * sizeof(float));
        }

        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int j = 0; j < H; j++) sum += h[j] * W_out[j * C + c];
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```