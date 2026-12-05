```hypothesis
Family: label-gru (tiny GRU with learned embeddings). Character-level language modeling benefits from sequential state; a 64-dim GRU on 64-dim embeddings captures n-gram statistics with neural smoothing and should exceed Kneser-Ney's 0.5157. If dev accuracy ≤ 0.50 the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
EMB_DIM = 64
HIDDEN = 64
BATCH = 64
LR = 1e-3
EPOCHS = 12
CLIP = 1.0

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
    byte_to_idx = {ord(c): i for i, c in enumerate(class_chars)}
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 16)
    y = np.array([byte_to_idx[r[0]] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]
    # map input bytes to indices
    X = np.vectorize(byte_to_idx.get)(X_bytes)

    rng = np.random.default_rng(SEED)
    # params
    emb = (rng.normal(0, 0.02, (65, EMB_DIM))).astype(np.float32)
    # GRU: z, r, h
    Wz = (rng.normal(0, 0.02, (EMB_DIM, HIDDEN))).astype(np.float32)
    Uz = (rng.normal(0, 0.02, (HIDDEN, HIDDEN))).astype(np.float32)
    bz = np.zeros(HIDDEN, np.float32)
    Wr = (rng.normal(0, 0.02, (EMB_DIM, HIDDEN))).astype(np.float32)
    Ur = (rng.normal(0, 0.02, (HIDDEN, HIDDEN))).astype(np.float32)
    br = np.zeros(HIDDEN, np.float32)
    Wh = (rng.normal(0, 0.02, (EMB_DIM, HIDDEN))).astype(np.float32)
    Uh = (rng.normal(0, 0.02, (HIDDEN, HIDDEN))).astype(np.float32)
    bh = np.zeros(HIDDEN, np.float32)
    Wy = (rng.normal(0, 0.02, (HIDDEN, 65))).astype(np.float32)
    by = np.zeros(65, np.float32)

    params = [emb, Wz, Uz, bz, Wr, Ur, br, Wh, Uh, bh, Wy, by]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def sigmoid(x): return 1.0 / (1.0 + np.exp(-x))
    def softmax(x): 
        x = x - x.max(axis=1, keepdims=True)
        e = np.exp(x); return e / e.sum(axis=1, keepdims=True)

    for ep in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = X[idx]          # (b, 16)
            yy = y[idx]         # (b,)
            bsz = x.shape[0]

            # forward
            h = np.zeros((bsz, HIDDEN), np.float32)
            hs = [h.copy()]
            xs_emb = []
            for step in range(16):
                e = emb[x[:, step]]          # (b, EMB_DIM)
                xs_emb.append(e)
                z = sigmoid(e @ Wz + h @ Uz + bz)
                r = sigmoid(e @ Wr + h @ Ur + br)
                h_tilde = np.tanh(e @ Wh + (r * h) @ Uh + bh)
                h = (1 - z) * h + z * h_tilde
                hs.append(h.copy())
            logits = h @ Wy + by              # (b, 65)
            probs = softmax(logits)
            loss = -np.log(probs[np.arange(bsz), yy] + 1e-12).mean()

            # backward
            dlogits = probs
            dlogits[np.arange(bsz), yy] -= 1.0
            dlogits /= bsz

            dWy = hs[-1].T @ dlogits
            dby = dlogits.sum(0)
            dh = dlogits @ Wy.T

            dWz = dUz = dbz = np.zeros_like(Wz), np.zeros_like(Uz), np.zeros_like(bz)
            dWr = dUr = dbr = np.zeros_like(Wr), np.zeros_like(Ur), np.zeros_like(br)
            dWh = dUh = dbh = np.zeros_like(Wh), np.zeros_like(Uh), np.zeros_like(bh)
            demb = np.zeros_like(emb)

            for step in reversed(range(16)):
                h_prev = hs[step]
                h_cur = hs[step+1]
                e = xs_emb[step]
                z = sigmoid(e @ Wz + h_prev @ Uz + bz)
                r = sigmoid(e @ Wr + h_prev @ Ur + br)
                h_tilde = np.tanh(e @ Wh + (r * h_prev) @ Uh + bh)

                # dh = dh_next * (1-z) + ... from next step already in dh
                dz = dh * (h_tilde - h_prev)
                dh_tilde = dh * z
                dr = (dh_tilde * (1 - h_tilde**2) * (h_prev @ Uh)).sum(axis=1, keepdims=True) * (r * (1-r))  # (b, H)
                # actually dr is (b, H), need to multiply by (h_prev @ Uh) per unit
                # Let's recompute carefully:
                # h_tilde = tanh(e@Wh + (r*h_prev)@Uh + bh)
                # d_tanh = 1 - h_tilde^2
                # d_input = dh_tilde * d_tanh   (b, H)
                d_input = dh_tilde * (1 - h_tilde**2)
                # gradients for Wh, Uh, bh
                dWh[...] = dWh + e.T @ d_input
                dUh[...] = dUh + (r * h_prev).T @ d_input
                dbh[...] = dbh + d_input.sum(0)
                # gradient for r
                dr = (d_input @ Uh.T) * h_prev   # (b, H)
                dr = dr * (r * (1-r))
                # gradient for z
                dz = dz * (z * (1-z))
                # gradients for Wz, Uz, bz
                dWz[...] = dWz + e.T @ dz
                dUz[...] = dUz + h_prev.T @ dz
                dbz[...] = dbz + dz.sum(0)
                # gradients for Wr, Ur, br
                dWr[...] = dWr + e.T @ dr
                dUr[...] = dUr + h_prev.T @ dr
                dbr[...] = dbr + dr.sum(0)
                # gradient for e
                de = dz @ Wz.T + dr @ Wr.T + d_input @ Wh.T
                demb[x[:, step]] += de
                # gradient for h_prev
                dh = dh * (1 - z) + dz @ Uz.T + dr @ Ur.T + (d_input @ Uh.T) * r

            grads = [demb, dWz, dUz, dbz, dWr, dUr, dbr, dWh, dUh, dbh, dWy, dby]
            # clip
            norm = math.sqrt(sum((g**2).sum() for g in grads))
            if norm > CLIP:
                grads = [g * CLIP / norm for g in grads]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9**t)
                v_hat = v[i] / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # save weights
    magic = 0x47525531  # GRU1
    out = struct.pack("<4i", magic, EMB_DIM, HIDDEN, 65)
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

static float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
static float tanh_f(float x) { return tanhf(x); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    float *w = (float *)slurp(argv[1], &nw);
    if (nw < 16 || ((int32_t *)w)[0] != 0x47525531) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)w;
    int EMB_DIM = hd[1], HIDDEN = hd[2], VOCAB = hd[3];
    if (VOCAB != 65) { fprintf(stderr, "vocab mismatch\n"); return 3; }
    float *p = w + 4; /* after magic, emb_dim, hidden, vocab */
    float *emb = p; p += 65 * EMB_DIM;
    float *Wz = p; p += EMB_DIM * HIDDEN;
    float *Uz = p; p += HIDDEN * HIDDEN;
    float *bz = p; p += HIDDEN;
    float *Wr = p; p += EMB_DIM * HIDDEN;
    float *Ur = p; p += HIDDEN * HIDDEN;
    float *br = p; p += HIDDEN;
    float *Wh = p; p += EMB_DIM * HIDDEN;
    float *Uh = p; p += HIDDEN * HIDDEN;
    float *bh = p; p += HIDDEN;
    float *Wy = p; p += HIDDEN * VOCAB;
    float *by = p; p += VOCAB;

    /* hardcoded byte->index mapping from card.class_chars */
    int map[256];
    for (int i=0;i<256;i++) map[i]=-1;
    const char *chars = "\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    for (int i=0;i<65;i++) map[(unsigned char)chars[i]] = i;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(HIDDEN, sizeof(float));
    float *h_new = malloc(HIDDEN * sizeof(float));
    float *e = malloc(EMB_DIM * sizeof(float));
    float *z = malloc(HIDDEN * sizeof(float));
    float *r = malloc(HIDDEN * sizeof(float));
    float *h_tilde = malloc(HIDDEN * sizeof(float));
    float *logits = malloc(VOCAB * sizeof(float));
    float *tmp = malloc(HIDDEN * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }
        memset(h, 0, HIDDEN * sizeof(float));
        for (int step = 0; step < 16; step++) {
            int idx = map[xi[step]];
            if (idx < 0) idx = 0;
            const float *emb_row = emb + idx * EMB_DIM;
            /* z = sigmoid(e@Wz + h@Uz + bz) */
            for (int j=0;j<HIDDEN;j++) { z[j] = bz[j]; }
            for (int j=0;j<EMB_DIM;j++) if (emb_row[j]!=0.0f) {
                float ev = emb_row[j];
                const float *wz = Wz + j * HIDDEN;
                for (int k2=0;k2<HIDDEN;k2++) z[k2] += ev * wz[k2];
            }
            for (int j=0;j<HIDDEN;j++) if (h[j]!=0.0f) {
                float hv = h[j];
                const float *uz = Uz + j * HIDDEN;
                for (int k2=0;k2<HIDDEN;k2++) z[k2] += hv * uz[k2];
            }
            for (int j=0;j<HIDDEN;j++) z[j] = sigmoid(z[j]);

            /* r = sigmoid(e@Wr + h@Ur + br) */
            for (int j=0;j<HIDDEN;j++) { r[j] = br[j]; }
            for (int j=0;j<EMB_DIM;j++) if (emb_row[j]!=0.0f) {
                float ev = emb_row[j];
                const float *wr = Wr + j * HIDDEN;
                for (int k2=0;k2<HIDDEN;k2++) r[k2] += ev * wr[k2];
            }
            for (int j=0;j<HIDDEN;j++) if (h[j]!=0.0f) {
                float hv = h[j];
                const float *ur = Ur + j * HIDDEN;
                for (int k2=0;k2<HIDDEN;k2++) r[k2] += hv * ur[k2];
            }
            for (int j=0;j<HIDDEN;j++) r[j] = sigmoid(r[j]);

            /* h_tilde = tanh(e@Wh + (r*h)@Uh + bh) */
            for (int j=0;j<HIDDEN;j++) { h_tilde[j] = bh[j]; }
            for (int j=0;j<EMB_DIM;j++) if (emb_row[j]!=0.0f) {
                float ev = emb_row[j];
                const float *wh = Wh + j * HIDDEN;
                for (int k2=0;k2<HIDDEN;k2++) h_tilde[k2] += ev * wh[k2];
            }
            for (int j=0;j<HIDDEN;j++) {
                float rv = r[j] * h[j];
                if (rv!=0.0f) {
                    const float *uh = Uh + j * HIDDEN;
                    for (int k2=0;k2<HIDDEN;k2++) h_tilde[k2] += rv * uh[k2];
                }
            }
            for (int j=0;j<HIDDEN;j++) h_tilde[j] = tanh_f(h_tilde[j]);

            /* h = (1-z)*h + z*h_tilde */
            for (int j=0;j<HIDDEN;j++) h[j] = (1.0f - z[j]) * h[j] + z[j] * h_tilde[j];
        }
        /* logits = h@Wy + by */
        for (int j=0;j<VOCAB;j++) logits[j] = by[j];
        for (int j=0;j<HIDDEN;j++) if (h[j]!=0.0f) {
            float hv = h[j];
            const float *wy = Wy + j * VOCAB;
            for (int k2=0;k2<VOCAB;k2++) logits[k2] += hv * wy[k2];
        }
        /* argmax */
        unsigned char best = 0;
        float best_val = logits[0];
        for (int j=1;j<VOCAB;j++) if (logits[j] > best_val) { best_val = logits[j]; best = (unsigned char)j; }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```