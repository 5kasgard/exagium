```hypothesis
We propose label-rnn: a tiny character-level RNN with shared embeddings and a single tanh recurrent layer. By sharing parameters across the 16 context positions, it captures sequential dependencies more efficiently than feedforward tables (label-linear, label-mlp16) and should generalize better than n-gram smoothing on this small dataset. Trained with Adam on the full 24k sequences, it targets >0.5157 dev accuracy (beating label-kn). If dev accuracy ≤0.5157, the data is too small for this neural model to surpass a well-tuned Kneser-Ney baseline.
```
```python
import json, math, struct, sys
import numpy as np

E, H, BATCH, EPOCHS, LR, L2, SEED = 16, 32, 64, 100, 1e-3, 1e-5, 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N = X_bytes.shape[0]

    unique_bytes = np.unique(X_bytes)
    V = len(unique_bytes)
    byte_to_idx = np.full(256, 255, dtype=np.uint8)
    byte_to_idx[unique_bytes] = np.arange(V, dtype=np.uint8)
    X_idx = byte_to_idx[X_bytes]

    rng = np.random.default_rng(SEED)
    embed = rng.normal(0, 0.1, (V, E)).astype(np.float32)
    W_xh = (rng.normal(0, np.sqrt(2.0/(E+H)), (E, H))).astype(np.float32)
    W_hh = (rng.normal(0, np.sqrt(2.0/(H+H)), (H, H))).astype(np.float32)
    b_h = np.zeros(H, np.float32)
    W_hy = (rng.normal(0, np.sqrt(2.0/(H+C)), (H, C))).astype(np.float32)
    b_y = np.zeros(C, np.float32)

    params = [embed, W_xh, W_hh, b_h, W_hy, b_y]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            x = X_idx[idx]
            yy = y[idx]
            B = x.shape[0]

            h = np.zeros((B, H), np.float32)
            h_list = []
            x_emb_list = []
            for t_step in range(d):
                x_emb = embed[x[:, t_step]]
                x_emb_list.append(x_emb)
                h = np.tanh(x_emb @ W_xh + h @ W_hh + b_h)
                h_list.append(h.copy())

            logits = h @ W_hy + b_y
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)

            dlogits = probs
            dlogits[np.arange(B), yy] -= 1.0
            dlogits /= B

            dW_hy = h_list[-1].T @ dlogits + L2 * W_hy
            db_y = dlogits.sum(axis=0)

            dh_next = dlogits @ W_hy.T
            dW_xh = np.zeros_like(W_xh)
            dW_hh = np.zeros_like(W_hh)
            db_h = np.zeros_like(b_h)
            dembed = np.zeros_like(embed)

            for t_step in reversed(range(d)):
                h_t = h_list[t_step]
                h_prev = h_list[t_step-1] if t_step > 0 else np.zeros((B, H), np.float32)
                x_emb = x_emb_list[t_step]
                dtanh = (1 - h_t * h_t) * dh_next
                dW_xh += x_emb.T @ dtanh
                dW_hh += h_prev.T @ dtanh
                db_h += dtanh.sum(axis=0)
                np.add.at(dembed, x[:, t_step], dtanh @ W_xh.T)
                dh_next = dtanh @ W_hh.T

            dW_xh += L2 * W_xh
            dW_hh += L2 * W_hh

            grads = [dembed, dW_xh, dW_hh, db_h, dW_hy, db_y]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    magic = 0x524E4E4C
    out = struct.pack("<5i", magic, V, E, H, C)
    out += byte_to_idx.tobytes()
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20 + 256) { fprintf(stderr, "bad weights: too small\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x524E4E4C) { fprintf(stderr, "bad weights: magic mismatch\n"); return 3; }
    int V = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (C != 65) { fprintf(stderr, "bad weights: C=%d expected 65\n", C); return 3; }
    const unsigned char *byte_to_idx = wb + 20;
    const float *embed = (const float *)(wb + 20 + 256);
    const float *W_xh = embed + (long)V * E;
    const float *W_hh = W_xh + (long)E * H;
    const float *b_h = W_hh + (long)H * H;
    const float *W_hy = b_h + H;
    const float *b_y = W_hy + (long)H * C;
    long expected = 20 + 256 + 4L * ((long)V * E + (long)E * H + (long)H * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * H);
    float *x_emb = malloc(sizeof(float) * E);
    float *logits = malloc(sizeof(float) * C);
    float *tmp = malloc(sizeof(float) * H);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }
        memset(h, 0, sizeof(float) * H);
        for (int t = 0; t < 16; t++) {
            uint8_t byte = xi[t];
            uint8_t idx = byte_to_idx[byte];
            if (idx >= V) { fprintf(stderr, "unknown byte %u at item %ld pos %d\n", byte, i, t); return 3; }
            const float *emb_row = embed + (long)idx * E;
            memcpy(x_emb, emb_row, sizeof(float) * E);
            for (int j = 0; j < H; j++) {
                float sum = b_h[j];
                for (int k = 0; k < E; k++) sum += x_emb[k] * W_xh[(long)k * H + j];
                for (int k = 0; k < H; k++) sum += h[k] * W_hh[(long)k * H + j];
                tmp[j] = tanhf(sum);
            }
            memcpy(h, tmp, sizeof(float) * H);
        }
        for (int c = 0; c < C; c++) {
            float sum = b_y[c];
            for (int j = 0; j < H; j++) sum += h[j] * W_hy[(long)j * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```