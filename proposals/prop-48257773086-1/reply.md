```hypothesis
Propose label-gru: a tiny GRU (embedding 32, hidden 64) that processes the 16-byte context sequentially.
Character-level language modeling benefits from recurrent state; a GRU captures variable-length dependencies
better than fixed-window n-grams or feed-forward nets. If dev accuracy stays below 0.5157, the model is
either too small or the 24k training examples are insufficient for recurrent training.
```

```python
import json, math, struct, sys
import numpy as np

EMBED_DIM = 32
HIDDEN_DIM = 64
BATCH = 64
LR = 1e-3
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8
EPOCHS = 20
SEED = 1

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
    char_to_idx = {ord(c): i for i, c in enumerate(class_chars)}
    C = card["classes"]          # 65
    VOCAB = 256                  # raw byte values

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 16)
    y_bytes = np.array([r[0] for r in records(sys.argv[3])], dtype=np.uint8)
    y = np.array([char_to_idx[b] for b in y_bytes], dtype=np.int64)
    n = X_bytes.shape[0]

    rng = np.random.default_rng(SEED)

    # parameters
    emb = rng.normal(0, 0.01, (VOCAB, EMBED_DIM)).astype(np.float32)
    # GRU weights
    W_ir = rng.normal(0, math.sqrt(2/(EMBED_DIM+HIDDEN_DIM)), (EMBED_DIM, HIDDEN_DIM)).astype(np.float32)
    W_hr = rng.normal(0, math.sqrt(2/(HIDDEN_DIM+HIDDEN_DIM)), (HIDDEN_DIM, HIDDEN_DIM)).astype(np.float32)
    b_ir = np.zeros(HIDDEN_DIM, np.float32); b_hr = np.zeros(HIDDEN_DIM, np.float32)
    W_iz = rng.normal(0, math.sqrt(2/(EMBED_DIM+HIDDEN_DIM)), (EMBED_DIM, HIDDEN_DIM)).astype(np.float32)
    W_hz = rng.normal(0, math.sqrt(2/(HIDDEN_DIM+HIDDEN_DIM)), (HIDDEN_DIM, HIDDEN_DIM)).astype(np.float32)
    b_iz = np.zeros(HIDDEN_DIM, np.float32); b_hz = np.zeros(HIDDEN_DIM, np.float32)
    W_ih = rng.normal(0, math.sqrt(2/(EMBED_DIM+HIDDEN_DIM)), (EMBED_DIM, HIDDEN_DIM)).astype(np.float32)
    W_hh = rng.normal(0, math.sqrt(2/(HIDDEN_DIM+HIDDEN_DIM)), (HIDDEN_DIM, HIDDEN_DIM)).astype(np.float32)
    b_ih = np.zeros(HIDDEN_DIM, np.float32); b_hh = np.zeros(HIDDEN_DIM, np.float32)
    W_out = rng.normal(0, math.sqrt(2/(HIDDEN_DIM+C)), (HIDDEN_DIM, C)).astype(np.float32)
    b_out = np.zeros(C, np.float32)

    params = [emb, W_ir, W_hr, b_ir, b_hr, W_iz, W_hz, b_iz, b_hz,
              W_ih, W_hh, b_ih, b_hh, W_out, b_out]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def sigmoid(x): return 1.0 / (1.0 + np.exp(-x))
    def softmax(x):
        x = x - x.max(axis=1, keepdims=True)
        e = np.exp(x); return e / e.sum(axis=1, keepdims=True)

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X_bytes[idx]          # (b, 16) uint8
            yb = y[idx]                # (b,)
            bsz = len(idx)

            # forward
            h = np.zeros((bsz, HIDDEN_DIM), np.float32)
            caches = []
            for step in range(16):
                x = emb[xb[:, step]]   # (b, E)
                # reset gate
                r = sigmoid(x @ W_ir + h @ W_hr + b_ir + b_hr)
                # update gate
                z = sigmoid(x @ W_iz + h @ W_hz + b_iz + b_hz)
                # candidate
                n_cand = np.tanh(x @ W_ih + r * (h @ W_hh + b_hh) + b_ih)
                h_new = (1 - z) * n_cand + z * h
                caches.append((x, h, r, z, n_cand))
                h = h_new
            logits = h @ W_out + b_out
            probs = softmax(logits)

            # loss gradient
            dlogits = probs
            dlogits[np.arange(bsz), yb] -= 1.0
            dlogits /= bsz

            # output layer grads
            dW_out = h.T @ dlogits
            db_out = dlogits.sum(axis=0)
            dh = dlogits @ W_out.T

            # GRU grads accumulators
            dW_ir = dW_hr = db_ir = db_hr = np.zeros_like(W_ir)
            dW_iz = dW_hz = db_iz = db_hz = np.zeros_like(W_iz)
            dW_ih = dW_hh = db_ih = db_hh = np.zeros_like(W_ih)
            demb = np.zeros_like(emb)

            for step in reversed(range(16)):
                x, h_prev, r, z, n_cand = caches[step]
                # h_new = (1-z)*n + z*h_prev
                dn = dh * (1 - z)
                dz = dh * (h_prev - n_cand)
                dh_prev = dh * z

                # n_cand = tanh(x@W_ih + r*(h_prev@W_hh + b_hh) + b_ih)
                dn_tanh = dn * (1 - n_cand**2)
                dW_ih += x.T @ dn_tanh
                db_ih += dn_tanh.sum(axis=0)
                dx_ih = dn_tanh @ W_ih.T
                dr = dn_tanh @ (W_hh.T * r)   # r * (h_prev@W_hh) part
                dW_hh += (r * h_prev).T @ dn_tanh
                db_hh += (r * dn_tanh).sum(axis=0)
                dh_prev += (r * dn_tanh) @ W_hh.T

                # z = sigmoid(x@W_iz + h_prev@W_hz + b_iz + b_hz)
                dz_sig = dz * z * (1 - z)
                dW_iz += x.T @ dz_sig
                db_iz += dz_sig.sum(axis=0)
                dx_iz = dz_sig @ W_iz.T
                dW_hz += h_prev.T @ dz_sig
                db_hz += dz_sig.sum(axis=0)
                dh_prev += dz_sig @ W_hz.T

                # r = sigmoid(x@W_ir + h_prev@W_hr + b_ir + b_hr)
                dr_sig = dr * r * (1 - r)
                dW_ir += x.T @ dr_sig
                db_ir += dr_sig.sum(axis=0)
                dx_ir = dr_sig @ W_ir.T
                dW_hr += h_prev.T @ dr_sig
                db_hr += dr_sig.sum(axis=0)
                dh_prev += dr_sig @ W_hr.T

                dx = dx_ih + dx_iz + dx_ir
                # embedding gradient
                for i in range(bsz):
                    demb[xb[i, step]] += dx[i]

                dh = dh_prev

            grads = [demb, dW_ir, dW_hr, db_ir, db_hr,
                     dW_iz, dW_hz, db_iz, db_hz,
                     dW_ih, dW_hh, db_ih, db_hh,
                     dW_out, db_out]

            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = BETA1 * m[i] + (1 - BETA1) * g
                v[i] = BETA2 * v[i] + (1 - BETA2) * (g * g)
                m_hat = m[i] / (1 - BETA1 ** t)
                v_hat = v[i] / (1 - BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    # write weights
    magic = 0x47525531  # 'GRU1'
    out = struct.pack("<5I", magic, VOCAB, EMBED_DIM, HIDDEN_DIM, C)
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

static float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    uint32_t *hd = (uint32_t *)wb;
    if (nw < 20 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights\n"); return 3; }
    int VOCAB = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }

    float *p = (float *)(hd + 5);
    float *emb = p; p += VOCAB * E;
    float *W_ir = p; p += E * H; float *W_hr = p; p += H * H;
    float *b_ir = p; p += H; float *b_hr = p; p += H;
    float *W_iz = p; p += E * H; float *W_hz = p; p += H * H;
    float *b_iz = p; p += H; float *b_hz = p; p += H;
    float *W_ih = p; p += E * H; float *W_hh = p; p += H * H;
    float *b_ih = p; p += H; float *b_hh = p; p += H;
    float *W_out = p; p += H * C; float *b_out = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *h_new = malloc(H * sizeof(float));
    float *r = malloc(H * sizeof(float));
    float *z = malloc(H * sizeof(float));
    float *n_cand = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < 16; step++) {
            float *x_emb = emb + xi[step] * E;
            // reset gate
            for (int j = 0; j < H; j++) {
                float sum = b_ir[j] + b_hr[j];
                for (int e = 0; e < E; e++) sum += x_emb[e] * W_ir[e * H + j];
                for (int hh = 0; hh < H; hh++) sum += h[hh] * W_hr[hh * H + j];
                r[j] = sigmoidf(sum);
            }
            // update gate
            for (int j = 0; j < H; j++) {
                float sum = b_iz[j] + b_hz[j];
                for (int e = 0; e < E; e++) sum += x_emb[e] * W_iz[e * H + j];
                for (int hh = 0; hh < H; hh++) sum += h[hh] * W_hz[hh * H + j];
                z[j] = sigmoidf(sum);
            }
            // candidate
            for (int j = 0; j < H; j++) {
                float sum = b_ih[j];
                for (int e = 0; e < E; e++) sum += x_emb[e] * W_ih[e * H + j];
                for (int hh = 0; hh < H; hh++) sum += r[hh] * h[hh] * W_hh[hh * H + j];
                sum += r[j] * b_hh[j]; // b_hh is added after r * h * W_hh, so r[j] * b_hh[j]
                n_cand[j] = tanhf(sum);
            }
            // new hidden
            for (int j = 0; j < H; j++) {
                h_new[j] = (1 - z[j]) * n_cand[j] + z[j] * h[j];
            }
            memcpy(h, h_new, H * sizeof(float));
        }
        // output
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int j = 0; j < H; j++) sum += h[j] * W_out[j * C + c];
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