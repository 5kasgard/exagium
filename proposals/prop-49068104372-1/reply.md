```hypothesis
Family: label-cnn (character-level CNN with embedding, 1D convolution, global max pooling, and linear output).
Why: CNNs capture local n-gram patterns of varying lengths via multiple filters, and global max pooling selects the most salient features, providing strong inductive bias for character sequences. This should outperform Kneser-Ney (0.5157) by learning distributed representations and non-linear combinations, while remaining fast at inference (few thousand ops/item).
Failure signal: If dev accuracy <= 0.5157 or inference cost exceeds label-kn, the hypothesis is falsified.
```

```python
import json, struct, sys
import numpy as np

# Constants
E = 32          # embedding dimension
F = 64          # number of filters
K = 3           # kernel size
D = 16          # context length
C = 65          # number of classes
SEED = 1
LR = 1e-3
BATCH = 64
EPOCHS = 100

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    class_chars = card["class_chars"]
    byte_to_idx = {ord(ch): i for i, ch in enumerate(class_chars)}

    X_bytes = records(sys.argv[2])
    y_bytes = records(sys.argv[3])
    N = len(X_bytes)

    X = np.zeros((N, D), dtype=np.int32)
    for i, rec in enumerate(X_bytes):
        for j, b in enumerate(rec):
            X[i, j] = byte_to_idx[b]
    y = np.array([byte_to_idx[r[0]] for r in y_bytes], dtype=np.int64)

    rng = np.random.default_rng(SEED)
    # Embedding
    emb = rng.normal(0, 0.01, (C, E)).astype(np.float32)
    # Conv
    conv_W = rng.normal(0, np.sqrt(2.0/(K*E)), (F, K, E)).astype(np.float32)
    conv_b = np.zeros(F, dtype=np.float32)
    # FC
    fc_W = rng.normal(0, np.sqrt(2.0/F), (F, C)).astype(np.float32)
    fc_b = np.zeros(C, dtype=np.float32)

    # Adam state
    params = [emb, conv_W, conv_b, fc_W, fc_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    indices = np.arange(N)
    for epoch in range(EPOCHS):
        rng.shuffle(indices)
        for start in range(0, N, BATCH):
            idx = indices[start:start+BATCH]
            x_batch = X[idx]
            y_batch = y[idx]
            B = len(idx)

            # Forward
            emb_batch = emb[x_batch]                     # (B, D, E)
            conv_out = np.zeros((B, D-K+1, F), np.float32)
            for t_pos in range(D-K+1):
                x_slice = emb_batch[:, t_pos:t_pos+K, :].reshape(B, -1)  # (B, K*E)
                conv_out[:, t_pos, :] = x_slice @ conv_W.reshape(F, -1).T + conv_b
            relu_out = np.maximum(conv_out, 0)
            pooled = relu_out.max(axis=1)                # (B, F)
            logits = pooled @ fc_W + fc_b                # (B, C)

            # Loss
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            loss = -np.log(probs[np.arange(B), y_batch] + 1e-12).mean()

            # Backward
            dlogits = probs.copy()
            dlogits[np.arange(B), y_batch] -= 1
            dlogits /= B

            dfc_W = pooled.T @ dlogits
            dfc_b = dlogits.sum(axis=0)
            dpooled = dlogits @ fc_W.T

            # Max-pooling gradient
            argmax_t = relu_out.argmax(axis=1)
            drelu = np.zeros_like(relu_out)
            for b in range(B):
                for f in range(F):
                    drelu[b, argmax_t[b, f], f] = dpooled[b, f]

            dconv = drelu * (conv_out > 0)

            dconv_W = np.zeros_like(conv_W)
            dconv_b = np.zeros_like(conv_b)
            demb = np.zeros_like(emb_batch)
            for t_pos in range(D-K+1):
                x_slice = emb_batch[:, t_pos:t_pos+K, :]
                dconv_t = dconv[:, t_pos, :]
                dconv_W += np.einsum('bke,bf->fke', x_slice, dconv_t)
                dconv_b += dconv_t.sum(axis=0)
                dx_slice = np.einsum('bf,fke->bke', dconv_t, conv_W)
                demb[:, t_pos:t_pos+K, :] += dx_slice

            demb_flat = demb.reshape(-1, E)
            x_flat = x_batch.reshape(-1)
            demb_emb = np.zeros_like(emb)
            np.add.at(demb_emb, x_flat, demb_flat)

            grads = [demb_emb, dconv_W, dconv_b, dfc_W, dfc_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1**t)
                v_hat = v[i] / (1 - beta2**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights
    out = struct.pack("<I", 0x434E4E31)  # magic 'CNN1'
    out += emb.astype("<f4").tobytes()
    out += conv_W.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_W.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    out += bytes([ord(ch) for ch in class_chars])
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
    unsigned char *w = slurp(argv[1], &nw);
    if (nw < 4) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = w[0] | w[1]<<8 | w[2]<<16 | w[3]<<24;
    if (magic != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }

    const int E = 32;
    const int F = 64;
    const int K = 3;
    const int D = 16;
    const int C = 65;
    const int T = D - K + 1;

    long expected_floats = (long)C*E + (long)F*K*E + F + (long)F*C + C;
    long expected_size = 4 + expected_floats * 4 + C;
    if (nw != expected_size) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected_size); return 3; }

    float *ptr = (float *)(w + 4);
    float *emb = ptr; ptr += C * E;
    float *conv_W = ptr; ptr += F * K * E;
    float *conv_b = ptr; ptr += F;
    float *fc_W = ptr; ptr += F * C;
    float *fc_b = ptr; ptr += C;
    unsigned char *class_chars = (unsigned char *)ptr;

    int byte_to_idx[256];
    for (int i = 0; i < 256; i++) byte_to_idx[i] = -1;
    for (int i = 0; i < C; i++) byte_to_idx[class_chars[i]] = i;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float emb_buf[D][E];
    float conv_out[T][F];
    float relu_out[T][F];
    float pooled[F];
    float logits[C];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }

        for (int j = 0; j < D; j++) {
            int idx = byte_to_idx[xi[j]];
            if (idx < 0) { fprintf(stderr, "invalid byte %d at position %d\n", xi[j], j); return 3; }
            memcpy(emb_buf[j], emb + idx * E, E * sizeof(float));
        }

        for (int t = 0; t < T; t++) {
            for (int f = 0; f < F; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    for (int e = 0; e < E; e++) {
                        sum += emb_buf[t + kk][e] * conv_W[(f * K + kk) * E + e];
                    }
                }
                conv_out[t][f] = sum;
            }
        }

        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int t = 0; t < T; t++) {
                float v = conv_out[t][f];
                relu_out[t][f] = v > 0 ? v : 0;
                if (relu_out[t][f] > maxv) maxv