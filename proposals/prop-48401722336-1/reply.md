```hypothesis
Family: label-gru — a GRU with per-byte embeddings processing the 16-byte context sequentially.
Why: Character-level language modeling benefits from sequential processing and parameter sharing across positions; a GRU captures variable-range dependencies with O(1) state size, outperforming fixed-window n-grams and position-wise MLPs at similar parameter counts.
Failure signal: If dev accuracy ≤ 0.40 (below label-gbdt), the recurrence adds no value over simpler models for this context length.
```
```python
import json, math, struct, sys

import numpy as np

SEED = 42
E = 32          # embedding dimension
H = 64          # GRU hidden size
LR = 1e-3
L2 = 1e-5
BATCH = 128
EPOCHS = 20


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    D = card["input"]["bytes"]
    C = card["classes"]

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    rng = np.random.default_rng(SEED)

    # Parameters
    emb = rng.normal(0, 0.02, (256, E)).astype(np.float32)

    W_z = rng.normal(0, 1/math.sqrt(E), (E, H)).astype(np.float32)
    W_r = rng.normal(0, 1/math.sqrt(E), (E, H)).astype(np.float32)
    W_h = rng.normal(0, 1/math.sqrt(E), (E, H)).astype(np.float32)

    U_z = rng.normal(0, 1/math.sqrt(H), (H, H)).astype(np.float32)
    U_r = rng.normal(0, 1/math.sqrt(H), (H, H)).astype(np.float32)
    U_h = rng.normal(0, 1/math.sqrt(H), (H, H)).astype(np.float32)

    b_z = np.zeros(H, np.float32)
    b_r = np.zeros(H, np.float32)
    b_h = np.zeros(H, np.float32)

    W_out = rng.normal(0, 1/math.sqrt(H), (H, C)).astype(np.float32)
    b_out = np.zeros(C, np.float32)

    params = [emb, W_z, W_r, W_h, U_z, U_r, U_h, b_z, b_r, b_h, W_out, b_out]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def sigmoid(x): return 1 / (1 + np.exp(-x))
    def softmax(x):
        x = x - x.max(axis=1, keepdims=True)
        e = np.exp(x)
        return e / e.sum(axis=1, keepdims=True)

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X_bytes[idx]
            yb = y[idx]
            B = xb.shape[0]

            # Forward pass storing intermediates for BPTT
            h_seq = np.zeros((B, D, H), np.float32)
            z_seq = np.zeros((B, D, H), np.float32)
            r_seq = np.zeros((B, D, H), np.float32)
            h_tilde_seq = np.zeros((B, D, H), np.float32)
            x_emb_seq = np.zeros((B, D, E), np.float32)
            h_prev = np.zeros((B, H), np.float32)

            for step in range(D):
                x_emb = emb[xb[:, step]]
                x_emb_seq[:, step] = x_emb

                z = sigmoid(x_emb @ W_z + h_prev @ U_z + b_z)
                r = sigmoid(x_emb @ W_r + h_prev @ U_r + b_r)
                h_tilde = np.tanh(x_emb @ W_h + (r * h_prev) @ U_h + b_h)
                h_new = (1 - z) * h_prev + z * h_tilde

                h_seq[:, step] = h_new
                z_seq[:, step] = z
                r_seq[:, step] = r
                h_tilde_seq[:, step] = h_tilde
                h_prev = h_new

            logits = h_prev @ W_out + b_out
            probs = softmax(logits)
            probs[np.arange(B), yb] -= 1
            probs /= B

            # Output grads
            dW_out = h_prev.T @ probs + L2 * W_out
            db_out = probs.sum(0)
            dh_next = probs @ W_out.T

            # GRU grads
            demb = np.zeros_like(emb)
            dW_z = np.zeros_like(W_z); dW_r = np.zeros_like(W_r); dW_h = np.zeros_like(W_h)
            dU_z = np.zeros_like(U_z); dU_r = np.zeros_like(U_r); dU_h = np.zeros_like(U_h)
            db_z = np.zeros_like(b_z); db_r = np.zeros_like(b_r); db_h = np.zeros_like(b_h)

            for step in reversed(range(D)):
                h_prev = h_seq[:, step-1] if step > 0 else np.zeros((B, H), np.float32)
                z = z_seq[:, step]; r = r_seq[:, step]; h_tilde = h_tilde_seq[:, step]
                x_emb = x_emb_seq[:, step]

                dh_tilde = dh_next * z
                dz = dh_next * (h_tilde - h_prev)
                dh_prev = dh_next * (1 - z)

                dtanh = dh_tilde * (1 - h_tilde**2)
                dW_h += x_emb.T @ dtanh
                dU_h += (r * h_prev).T @ dtanh
                db_h += dtanh.sum(0)
                dx_emb_h = dtanh @ W_h.T
                d_rh = dtanh @ U_h.T
                dr = d_rh * h_prev
                dh_prev += d_rh * r

                dsig_r = dr * r * (1 - r)
                dW_r += x_emb.T @ dsig_r
                dU_r += h_prev.T @ dsig_r
                db_r += dsig_r.sum(0)
                dx_emb_r = dsig_r @ W_r.T
                dh_prev += dsig_r @ U_r.T

                dsig_z = dz * z * (1 - z)
                dW_z += x_emb.T @ dsig_z
                dU_z += h_prev.T @ dsig_z
                db_z += dsig_z.sum(0)
                dx_emb_z = dsig_z @ W_z.T
                dh_prev += dsig_z @ U_z.T

                dx_emb = dx_emb_h + dx_emb_r + dx_emb_z
                for b in range(B):
                    demb[xb[b, step]] += dx_emb[b]

                dh_next = dh_prev

            dW_z += L2 * W_z; dW_r += L2 * W_r; dW_h += L2 * W_h
            dU_z += L2 * U_z; dU_r += L2 * U_r; dU_h += L2 * U_h

            grads = [demb, dW_z, dW_r, dW_h, dU_z, dU_r, dU_h, db_z, db_r, db_h, dW_out, db_out]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights: magic, D, E, H, C, then arrays in fixed order
    magic = 0x47525531  # "GRU1"
    out = struct.pack("<5i", magic, D, E, H, C)
    out += emb.astype("<f4").tobytes()
    out += W_z.astype("<f4").tobytes()
    out += W_r.astype("<f4").tobytes()
    out += W_h.astype("<f4").tobytes()
    out += U_z.astype("<f4").tobytes()
    out += U_r.astype("<f4").tobytes()
    out += U_h.astype("<f4").tobytes()
    out += b_z.astype("<f4").tobytes()
    out += b_r.astype("<f4").tobytes()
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights\n"); return 3; }
    int D = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (D != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }

    long expected = 20 + 4L * (256L*E + 3L*E*H + 3L*H*H + 3L*H + (long)H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *p = (float *)(wb + 20);
    float *emb = p; p += 256 * E;
    float *W_z = p; p += E * H;
    float *W_r = p; p += E * H;
    float *W_h = p; p += E * H;
    float *U_z = p; p += H * H;
    float *U_r = p; p += H * H;
    float *U_h = p; p += H * H;
    float *b_z = p; p += H;
    float *b_r = p; p += H;
    float *b_h = p; p += H;
    float *W_out = p; p += H * C;
    float *b_out = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *z_gate = malloc(H * sizeof(float));
    float *r_gate = malloc(H * sizeof(float));
    float *h_tilde = malloc(H * sizeof(float));
    float *x_emb = malloc(E * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }

        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < D; step++) {
            const float *e = emb + xi[step] * E;
            memcpy(x_emb, e, E * sizeof(float));

            for (int j = 0; j < H; j++) {
                float sum = b_z[j];
                for (int k = 0; k < E; k++) sum += x_emb[k] * W_z[k * H + j];
                for (int k = 0; k < H; k++) sum += h[k] * U_z[k * H + j];
                z_gate[j] = sigmoid_f(sum);
            }
            for (int j = 0; j < H; j++) {
                float sum = b_r[j];
                for (int k = 0; k < E; k++) sum += x_emb[k] * W_r[k * H + j];
                for (int k = 0; k < H; k++) sum += h[k] * U_r[k * H + j];
                r_gate[j] = sigmoid_f(sum);
            }
            for (int j = 0; j < H; j++) {
                float sum = b_h[j];
                for (int k = 0; k < E; k++) sum += x_emb[k] * W_h[k * H + j];
                for (int k = 0; k < H; k++) sum += r_gate[k] * h[k] * U_h[k * H + j];
                h_tilde[j] = tanhf(sum);
            }
            for (int j = 0; j < H; j++) {
                h[j] = (1.0f - z_gate[j]) * h[j] + z_gate[j] * h_tilde[j];
            }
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