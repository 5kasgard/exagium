```hypothesis
Family: label-gru (character-level GRU with shared embeddings). A single-layer GRU (hidden=64, emb=32) processes the 16-byte context sequentially, capturing positional and sequential dependencies that n-grams and feedforward nets miss. The 65-class output uses a linear projection from the final hidden state. On 24k training sequences (384k chars), this tiny recurrent model should generalize better than Kneser-Ney by learning distributed representations; dev accuracy >0.52 beats label-kn (0.5157). If dev accuracy <0.45, the capacity or optimization is insufficient for this data scale.
```

```python
"""label-gru: Character-level GRU for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy only. Exports weights for C inference.
Format: magic(0x47525531), d, vocab, emb, hidden, classes; then float32 arrays in order:
emb[vocab][emb], W_z[emb+hidden][hidden], b_z[hidden], W_r[emb+hidden][hidden], b_r[hidden],
W_h[emb+hidden][hidden], b_h[hidden], W_out[hidden][classes], b_out[classes]."""
import json, math, struct, sys

import numpy as np

EMB_DIM = 32
HIDDEN_DIM = 64
VOCAB_SIZE = 256
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Initialize parameters
    scale = math.sqrt(6.0 / (EMB_DIM + HIDDEN_DIM))
    emb = (rng.uniform(-1, 1, (VOCAB_SIZE, EMB_DIM)) * math.sqrt(6.0 / VOCAB_SIZE)).astype(np.float32)

    # GRU gates: combined input [x; h] -> hidden
    W_z = (rng.uniform(-1, 1, (EMB_DIM + HIDDEN_DIM, HIDDEN_DIM)) * scale).astype(np.float32)
    b_z = np.zeros(HIDDEN_DIM, np.float32)
    W_r = (rng.uniform(-1, 1, (EMB_DIM + HIDDEN_DIM, HIDDEN_DIM)) * scale).astype(np.float32)
    b_r = np.zeros(HIDDEN_DIM, np.float32)
    W_h = (rng.uniform(-1, 1, (EMB_DIM + HIDDEN_DIM, HIDDEN_DIM)) * scale).astype(np.float32)
    b_h = np.zeros(HIDDEN_DIM, np.float32)

    W_out = (rng.uniform(-1, 1, (HIDDEN_DIM, C)) * math.sqrt(6.0 / HIDDEN_DIM)).astype(np.float32)
    b_out = np.zeros(C, np.float32)

    params = [emb, W_z, b_z, W_r, b_r, W_h, b_h, W_out, b_out]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # Forward
            h = np.zeros((bsz, HIDDEN_DIM), np.float32)
            for step in range(d):
                x_emb = emb[xb[:, step]]  # [bsz, emb]
                xh = np.concatenate([x_emb, h], axis=1)  # [bsz, emb+hidden]

                z = sigmoid(xh @ W_z + b_z)
                r = sigmoid(xh @ W_r + b_r)
                rh = r * h
                xrh = np.concatenate([x_emb, rh], axis=1)
                h_tilde = np.tanh(xrh @ W_h + b_h)
                h = (1 - z) * h + z * h_tilde

            logits = h @ W_out + b_out  # [bsz, C]
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)

            # Loss gradient
            grad_logits = probs
            grad_logits[np.arange(bsz), yb] -= 1.0
            grad_logits /= bsz

            # Backward through output
            grad_W_out = h.T @ grad_logits
            grad_b_out = grad_logits.sum(axis=0)
            grad_h = grad_logits @ W_out.T

            # Backward through GRU (BPTT)
            grad_emb = np.zeros_like(emb)
            grad_W_z = np.zeros_like(W_z)
            grad_b_z = np.zeros_like(b_z)
            grad_W_r = np.zeros_like(W_r)
            grad_b_r = np.zeros_like(b_r)
            grad_W_h = np.zeros_like(W_h)
            grad_b_h = np.zeros_like(b_h)

            dh_next = np.zeros((bsz, HIDDEN_DIM), np.float32)
            for step in reversed(range(d)):
                x_emb = emb[xb[:, step]]
                xh = np.concatenate([x_emb, h if step == d-1 else hs[step]], axis=1)  # need history

            # We need to store intermediate values for BPTT. Recompute forward storing history.
            hs = np.zeros((bsz, d, HIDDEN_DIM), np.float32)
            zs = np.zeros((bsz, d, HIDDEN_DIM), np.float32)
            rs = np.zeros((bsz, d, HIDDEN_DIM), np.float32)
            h_tildes = np.zeros((bsz, d, HIDDEN_DIM), np.float32)
            xhs = np.zeros((bsz, d, EMB_DIM + HIDDEN_DIM), np.float32)
            xrhs = np.zeros((bsz, d, EMB_DIM + HIDDEN_DIM), np.float32)

            h = np.zeros((bsz, HIDDEN_DIM), np.float32)
            for step in range(d):
                x_emb = emb[xb[:, step]]
                xh = np.concatenate([x_emb, h], axis=1)
                z = sigmoid(xh @ W_z + b_z)
                r = sigmoid(xh @ W_r + b_r)
                rh = r * h
                xrh = np.concatenate([x_emb, rh], axis=1)
                h_tilde = np.tanh(xrh @ W_h + b_h)
                h = (1 - z) * h + z * h_tilde

                hs[:, step] = h
                zs[:, step] = z
                rs[:, step] = r
                h_tildes[:, step] = h_tilde
                xhs[:, step] = xh
                xrhs[:, step] = xrh

            # Now backward
            dh = grad_h
            for step in reversed(range(d)):
                x_emb = emb[xb[:, step]]
                z = zs[:, step]
                r = rs[:, step]
                h_tilde = h_tildes[:, step]
                h_prev = hs[:, step-1] if step > 0 else np.zeros((bsz, HIDDEN_DIM), np.float32)
                xh = xhs[:, step]
                xrh = xrhs[:, step]

                # h = (1-z)*h_prev + z*h_tilde
                dz = (h_tilde - h_prev) * dh
                dh_tilde = z * dh
                dh_prev = (1 - z) * dh

                # h_tilde = tanh(xrh @ W_h + b_h)
                dtanh = (1 - h_tilde**2) * dh_tilde
                grad_W_h += xrh.T @ dtanh
                grad_b_h += dtanh.sum(axis=0)
                dxrh = dtanh @ W_h.T

                # xrh = [x_emb, r*h_prev]
                dx_emb_h = dxrh[:, :EMB_DIM]
                drh = dxrh[:, EMB_DIM:]

                # rh = r * h_prev
                dr = h_prev * drh
                dh_prev += r * drh

                # r = sigmoid(xh @ W_r + b_r)
                dsig_r = r * (1 - r) * dr
                grad_W_r += xh.T @ dsig_r
                grad_b_r += dsig_r.sum(axis=0)
                dxh_r = dsig_r @ W_r.T

                # z = sigmoid(xh @ W_z + b_z)
                dsig_z = z * (1 - z) * dz
                grad_W_z += xh.T @ dsig_z
                grad_b_z += dsig_z.sum(axis=0)
                dxh_z = dsig_z @ W_z.T

                dxh = dxh_r + dxh_z
                dx_emb_z = dxh[:, :EMB_DIM]
                dh_prev += dxh[:, EMB_DIM:]

                dx_emb = dx_emb_h + dx_emb_z
                np.add.at(grad_emb, xb[:, step], dx_emb)

                dh = dh_prev + dh_next
                dh_next = np.zeros_like(dh)

            # Add L2 gradients
            grad_emb += L2 * emb
            grad_W_z += L2 * W_z
            grad_W_r += L2 * W_r
            grad_W_h += L2 * W_h
            grad_W_out += L2 * W_out

            grads = [grad_emb, grad_W_z, grad_b_z, grad_W_r, grad_b_r, grad_W_h, grad_b_h, grad_W_out, grad_b_out]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    magic = 0x47525531  # "GRU1"
    header = struct.pack("<6i", magic, d, VOCAB_SIZE, EMB_DIM, HIDDEN_DIM, C)
    out = header
    for p in params:
        out += p.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-gru inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes (d=16). Output: 1 byte class index (argmax).
 * Weights format: magic(0x47525531), d, vocab, emb, hidden, classes; then float32 arrays. */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], vocab = hd[2], emb_dim = hd[3], hidden_dim = hd[4], C = hd[5];
    if (d != 16 || vocab != 256 || C != 65 || C < 1 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }

    const float *p = (const float *)(hd + 6);
    const float *emb = p; p += (long)vocab * emb_dim;
    const float *W_z = p; p += (long)(emb_dim + hidden_dim) * hidden_dim;
    const float *b_z = p; p += hidden_dim;
    const float *W_r = p; p += (long)(emb_dim + hidden_dim) * hidden_dim;
    const float *b_r = p; p += hidden_dim;
    const float *W_h = p; p += (long)(emb_dim + hidden_dim) * hidden_dim;
    const float *b_h = p; p += hidden_dim;
    const float *W_out = p; p += (long)hidden_dim * C;
    const float *b_out = p; p += C;

    long expected = 24 + 4L * ((long)vocab * emb_dim +
                               3L * (emb_dim + hidden_dim) * hidden_dim + 3L * hidden_dim +
                               (long)hidden_dim * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(hidden_dim, sizeof(float));
    float *xh = malloc((emb_dim + hidden_dim) * sizeof(float));
    float *xrh = malloc((emb_dim + hidden_dim) * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *z = malloc(hidden_dim * sizeof(float));
    float *r = malloc(hidden_dim * sizeof(float));
    float *h_tilde = malloc(hidden_dim * sizeof(float));
    float *rh = malloc(hidden_dim * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, hidden_dim * sizeof(float));
        for (int step = 0; step < d; step++) {
            const float *e = emb + (long)xi[step] * emb_dim;
            memcpy(xh, e, emb_dim * sizeof(float));
            memcpy(xh + emb_dim, h, hidden_dim * sizeof(float));

            // z = sigmoid(xh @ W_z + b_z)
            for (int j = 0; j < hidden_dim; j++) {
                float sum = b_z[j];
                for (int k = 0; k < emb_dim + hidden_dim; k++) sum += xh[k] * W_z[(long)k * hidden_dim + j];
                z[j] = sigmoidf(sum);
            }
            // r = sigmoid(xh @ W_r + b_r)
            for (int j = 0; j < hidden_dim; j++) {
                float sum = b_r[j];
                for (int k = 0; k < emb_dim + hidden_dim; k++) sum += xh[k] * W_r[(long)k * hidden_dim + j];
                r[j] = sigmoidf(sum);
            }
            // rh = r * h
            for (int j = 0; j < hidden_dim; j++) rh[j] = r[j] * h[j];
            // xrh = [e, rh]
            memcpy(xrh, e, emb_dim * sizeof(float));
            memcpy(xrh + emb_dim, rh, hidden_dim * sizeof(float));
            // h_tilde = tanh(xrh @ W_h + b_h)
            for (int j = 0; j < hidden_dim; j++) {
                float sum = b_h[j];
                for (int k = 0; k < emb_dim + hidden_dim; k++) sum += xrh[k] * W_h[(long)k * hidden_dim + j];
                h_tilde[j] = tanhf(sum);
            }
            // h = (1-z)*h + z*h_tilde
            for (int j = 0; j < hidden_dim; j++) h[j] = (1.0f - z[j]) * h[j] + z[j] * h_tilde[j];
        }
        // logits = h @ W_out + b_out
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int j = 0; j < hidden_dim; j++) sum += h[j] * W_out[(long)j * C + c];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```