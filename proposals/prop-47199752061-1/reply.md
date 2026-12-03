```hypothesis
A 64-unit GRU with 32-dim embeddings processes the 16-byte context sequentially, capturing variable-length dependencies better than fixed-order n-grams. Deterministic Adam training on the full 24k sequences should exceed 0.52 accuracy; if dev accuracy stays ≤0.5157 the architecture is insufficient for this data scale.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
EMBED_DIM = 32
HIDDEN_DIM = 64
BATCH = 64
LR = 1e-3
EPOCHS = 12
L2 = 1e-5

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    class_chars = card["class_chars"]
    char_to_idx = {ch: i for i, ch in enumerate(class_chars)}
    VOCAB = len(class_chars)          # 65
    CTX = card["input"]["bytes"]      # 16

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, CTX)
    y_bytes = np.array([r[0] for r in records(sys.argv[3])], dtype=np.uint8)

    # map bytes to 0..64 using the card's class_chars order
    X = np.vectorize(char_to_idx.get)(X_bytes)
    y = np.vectorize(char_to_idx.get)(y_bytes)

    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # parameters
    emb = (rng.uniform(-1, 1, (VOCAB, EMBED_DIM)) * math.sqrt(6.0 / VOCAB)).astype(np.float32)
    # GRU weights: [W_ir, W_iz, W_ih] (embed_dim x 3*hidden), [W_hr, W_hz, W_hh] (hidden x 3*hidden)
    W_ix = (rng.uniform(-1, 1, (EMBED_DIM, 3 * HIDDEN_DIM)) * math.sqrt(6.0 / EMBED_DIM)).astype(np.float32)
    W_hx = (rng.uniform(-1, 1, (HIDDEN_DIM, 3 * HIDDEN_DIM)) * math.sqrt(6.0 / HIDDEN_DIM)).astype(np.float32)
    b_ix = np.zeros(3 * HIDDEN_DIM, np.float32)
    b_hx = np.zeros(3 * HIDDEN_DIM, np.float32)
    # output layer
    W_out = (rng.uniform(-1, 1, (HIDDEN_DIM, VOCAB)) * math.sqrt(6.0 / HIDDEN_DIM)).astype(np.float32)
    b_out = np.zeros(VOCAB, np.float32)

    params = [emb, W_ix, W_hx, b_ix, b_hx, W_out, b_out]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax(x):
        x = x - x.max(axis=1, keepdims=True)
        e = np.exp(x)
        return e / e.sum(axis=1, keepdims=True)

    def forward(batch_x):
        # batch_x: (B, 16) int indices
        B = batch_x.shape[0]
        h = np.zeros((B, HIDDEN_DIM), np.float32)
        for t in range(CTX):
            e = emb[batch_x[:, t]]                 # (B, E)
            gates = e @ W_ix + b_ix + h @ W_hx + b_hx  # (B, 3H)
            r = 1 / (1 + np.exp(-gates[:, :HIDDEN_DIM]))
            z = 1 / (1 + np.exp(-gates[:, HIDDEN_DIM:2*HIDDEN_DIM]))
            n_ = np.tanh(gates[:, 2*HIDDEN_DIM:] + r * (h @ W_hx[:, 2*HIDDEN_DIM:] + b_hx[2*HIDDEN_DIM:]))
            h = (1 - z) * n_ + z * h
        logits = h @ W_out + b_out
        return logits, h

    t = 0
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            bx, by = X[idx], y[idx]
            logits, h = forward(bx)
            probs = softmax(logits)
            probs[np.arange(len(by)), by] -= 1.0
            grads_logits = probs / len(by)

            # backprop through output
            grad_W_out = h.T @ grads_logits + L2 * W_out
            grad_b_out = grads_logits.sum(0)
            grad_h = grads_logits @ W_out.T

            # backprop through GRU (BPTT)
            grad_emb = np.zeros_like(emb)
            grad_W_ix = np.zeros_like(W_ix)
            grad_W_hx = np.zeros_like(W_hx)
            grad_b_ix = np.zeros_like(b_ix)
            grad_b_hx = np.zeros_like(b_hx)

            dh_next = grad_h
            h_seq = np.zeros((len(bx), CTX + 1, HIDDEN_DIM), np.float32)
            h_seq[:, 0] = 0
            # recompute forward to store h at each step
            for t_step in range(CTX):
                e = emb[bx[:, t_step]]
                gates = e @ W_ix + b_ix + h_seq[:, t_step] @ W_hx + b_hx
                r = 1 / (1 + np.exp(-gates[:, :HIDDEN_DIM]))
                z = 1 / (1 + np.exp(-gates[:, HIDDEN_DIM:2*HIDDEN_DIM]))
                n_ = np.tanh(gates[:, 2*HIDDEN_DIM:] + r * (h_seq[:, t_step] @ W_hx[:, 2*HIDDEN_DIM:] + b_hx[2*HIDDEN_DIM:]))
                h_seq[:, t_step + 1] = (1 - z) * n_ + z * h_seq[:, t_step]

            for t_step in reversed(range(CTX)):
                h_prev = h_seq[:, t_step]
                h_cur = h_seq[:, t_step + 1]
                e = emb[bx[:, t_step]]
                gates = e @ W_ix + b_ix + h_prev @ W_hx + b_hx
                r = 1 / (1 + np.exp(-gates[:, :HIDDEN_DIM]))
                z = 1 / (1 + np.exp(-gates[:, HIDDEN_DIM:2*HIDDEN_DIM]))
                n_pre = gates[:, 2*HIDDEN_DIM:] + r * (h_prev @ W_hx[:, 2*HIDDEN_DIM:] + b_hx[2*HIDDEN_DIM:])
                n_ = np.tanh(n_pre)

                dh = dh_next
                dz = dh * (h_prev - n_)
                dn_ = dh * (1 - z)
                dr = dn_ * (1 - n_**2) * (h_prev @ W_hx[:, 2*HIDDEN_DIM:] + b_hx[2*HIDDEN_DIM:])
                dgates = np.hstack([dr * r * (1 - r), dz * z * (1 - z), dn_ * (1 - n_**2)])

                grad_W_ix += e.T @ dgates
                grad_b_ix += dgates.sum(0)
                grad_W_hx += h_prev.T @ dgates
                grad_b_hx += dgates.sum(0)
                grad_emb[bx[:, t_step]] += dgates @ W_ix.T
                dh_next = dgates @ W_hx.T
                dh_next[:, :HIDDEN_DIM] += dh * z  # from h_cur = (1-z)*n + z*h_prev

            grads = [grad_emb, grad_W_ix, grad_W_hx, grad_b_ix, grad_b_hx, grad_W_out, grad_b_out]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m = 0.9 * m + 0.1 * gr
                v = 0.999 * v + 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
                state[i] = (m, v)

    # write weights.bin
    magic = 0x47525531  # "GRU1"
    header = struct.pack("<iiiii", magic, VOCAB, EMBED_DIM, HIDDEN_DIM, CTX)
    out = header
    out += emb.astype("<f4").tobytes()
    out += W_ix.astype("<f4").tobytes()
    out += W_hx.astype("<f4").tobytes()
    out += b_ix.astype("<f4").tobytes()
    out += b_hx.astype("<f4").tobytes()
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

/* hard-coded class_chars from the card */
static const unsigned char class_chars[65] = {
    '\n',' ','!','$', '&', '\'', ',', '-', '.', '3', ':', ';', '?',
    'A','B','C','D','E','F','G','H','I','J','K','L','M','N','O','P','Q','R','S','T','U','V','W','X','Y','Z',
    'a','b','c','d','e','f','g','h','i','j','k','l','m','n','o','p','q','r','s','t','u','v','w','x','y','z'
};
static int8_t char_to_idx[256];

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    for (int i = 0; i < 256; i++) char_to_idx[i] = -1;
    for (int i = 0; i < 65; i++) char_to_idx[class_chars[i]] = i;

    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights\n"); return 3; }
    int VOCAB = hd[1], EMBED_DIM = hd[2], HIDDEN_DIM = hd[3], CTX = hd[4];
    if (VOCAB != 65 || CTX != 16) { fprintf(stderr, "unexpected dims\n"); return 3; }

    size_t expected = 20 +
        (size_t)VOCAB * EMBED_DIM * 4 +
        (size_t)EMBED_DIM * 3 * HIDDEN_DIM * 4 +
        (size_t)HIDDEN_DIM * 3 * HIDDEN_DIM * 4 +
        (size_t)3 * HIDDEN_DIM * 4 * 2 +
        (size_t)HIDDEN_DIM * VOCAB * 4 +
        (size_t)VOCAB * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *emb = p; p += VOCAB * EMBED_DIM;
    const float *W_ix = p; p += EMBED_DIM * 3 * HIDDEN_DIM;
    const float *W_hx = p; p += HIDDEN_DIM * 3 * HIDDEN_DIM;
    const float *b_ix = p; p += 3 * HIDDEN_DIM;
    const float *b_hx = p; p += 3 * HIDDEN_DIM;
    const float *W_out = p; p += HIDDEN_DIM * VOCAB;
    const float *b_out = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(HIDDEN_DIM, sizeof(float));
    float *gates = malloc(3 * HIDDEN_DIM * sizeof(float));
    float *logits = malloc(VOCAB * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != CTX) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, CTX); return 3; }
        memset(h, 0, HIDDEN_DIM * sizeof(float));
        for (int t = 0; t < CTX; t++) {
            int idx = char_to_idx[xi[t]];
            if (idx < 0) idx = 0;
            const float *e = emb + idx * EMBED_DIM;
            /* gates = e @ W_ix + b_ix + h @ W_hx + b_hx */
            for (int j = 0; j < 3 * HIDDEN_DIM; j++) {
                float sum = b_ix[j] + b_hx[j];
                for (int k2 = 0; k2 < EMBED_DIM; k2++) sum += e[k2] * W_ix[k2 * (3 * HIDDEN_DIM) + j];
                for (int k2 = 0; k2 < HIDDEN_DIM; k2++) sum += h[k2] * W_hx[k2 * (3 * HIDDEN_DIM) + j];
                gates[j] = sum;
            }
            /* r, z, n */
            for (int j = 0; j < HIDDEN_DIM; j++) {
                float r = 1.0f / (1.0f + expf(-gates[j]));
                float z = 1.0f / (1.0f + expf(-gates[HIDDEN_DIM + j]));
                float n_pre = gates[2 * HIDDEN_DIM + j];
                for (int k2 = 0; k2 < HIDDEN_DIM; k2++) n_pre += r * h[k2] * W_hx[k2 * (3 * HIDDEN_DIM) + 2 * HIDDEN_DIM + j];
                n_pre += r * b_hx[2 * HIDDEN_DIM + j];
                float n_ = tanhf(n_pre);
                h[j] = (1.0f - z) * n_ + z * h[j];
            }
        }
        /* logits = h @ W_out + b_out */
        for (int c = 0; c < VOCAB; c++) {
            float sum = b_out[c];
            for (int j = 0; j < HIDDEN_DIM; j++) sum += h[j] * W_out[j * VOCAB + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < VOCAB; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```