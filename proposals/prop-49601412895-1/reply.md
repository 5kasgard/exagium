```hypothesis
Family: label-gru (character-level GRU language model). A 16-step GRU with 64-dim embeddings and 128 hidden units processes the context sequentially, capturing arbitrary-order dependencies that n-gram smoothers approximate with fixed context. The recurrent inductive bias matches the sequential nature of text; 24k training sequences (384k chars) suffice for a tiny GRU. If dev accuracy stays below 0.5157, the data is too scarce for recurrent models to beat Kneser-Ney's statistical smoothing.
```
```python
"""label-gru: character-level GRU next-byte predictor.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, numpy only."""
import json, math, struct, sys

import numpy as np

# Architecture
E = 64          # embedding dim
H = 128         # hidden dim
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
CLIP = 1.0      # gradient clip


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
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Parameters
    # Embedding: C x E
    Emb = (rng.normal(0, 0.02, (C, E))).astype(np.float32)

    # GRU: concat [x; h] has dim E+H
    D = E + H
    # W_z, W_r, W_h: D x H each
    Wz = (rng.normal(0, math.sqrt(2.0 / D), (D, H))).astype(np.float32)
    Wr = (rng.normal(0, math.sqrt(2.0 / D), (D, H))).astype(np.float32)
    Wh = (rng.normal(0, math.sqrt(2.0 / D), (D, H))).astype(np.float32)
    bz = np.zeros(H, np.float32)
    br = np.zeros(H, np.float32)
    bh = np.zeros(H, np.float32)

    # Output: H -> C
    Wout = (rng.normal(0, math.sqrt(2.0 / H), (H, C))).astype(np.float32)
    bout = np.zeros(C, np.float32)

    params = [Emb, Wz, Wr, Wh, bz, br, bh, Wout, bout]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward_batch(xb, h0=None):
        """xb: (B, d) uint8. Returns logits (B, C), final h (B, H)."""
        B = xb.shape[0]
        if h0 is None:
            h = np.zeros((B, H), np.float32)
        else:
            h = h0
        for step in range(d):
            x_emb = Emb[xb[:, step]]          # (B, E)
            concat = np.concatenate([x_emb, h], axis=1)  # (B, D)
            z = sigmoid(concat @ Wz + bz)
            r = sigmoid(concat @ Wr + br)
            concat_r = np.concatenate([x_emb, r * h], axis=1)
            h_tilde = np.tanh(concat_r @ Wh + bh)
            h = (1 - z) * h + z * h_tilde
        logits = h @ Wout + bout
        return logits, h

    def loss_grad(logits, yb):
        """Cross-entropy loss and dlogits."""
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(B), yb] + 1e-12).mean()
        dlogits = probs
        dlogits[np.arange(B), yb] -= 1.0
        dlogits /= B
        return loss, dlogits

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            B = xb.shape[0]

            # Forward
            h = np.zeros((B, H), np.float32)
            # Store intermediates for backward
            hs = [h.copy()]
            concat_zs, concat_rs, concat_hs = [], [], []
            zs, rs, h_tildes = [], [], []
            x_embs = []

            for step in range(d):
                x_emb = Emb[xb[:, step]]
                x_embs.append(x_emb)
                concat = np.concatenate([x_emb, h], axis=1)
                concat_zs.append(concat)
                z = sigmoid(concat @ Wz + bz)
                zs.append(z)
                concat_rs.append(concat)
                r = sigmoid(concat @ Wr + br)
                rs.append(r)
                concat_r = np.concatenate([x_emb, r * h], axis=1)
                concat_hs.append(concat_r)
                h_tilde = np.tanh(concat_r @ Wh + bh)
                h_tildes.append(h_tilde)
                h = (1 - z) * h + z * h_tilde
                hs.append(h.copy())

            logits = h @ Wout + bout
            loss, dlogits = loss_grad(logits, yb)

            # Backward
            dWout = hs[-1].T @ dlogits
            dbout = dlogits.sum(axis=0)
            dh = dlogits @ Wout.T

            # Initialize grads
            dEmb = np.zeros_like(Emb)
            dWz = np.zeros_like(Wz); dbz = np.zeros_like(bz)
            dWr = np.zeros_like(Wr); dbr = np.zeros_like(br)
            dWh = np.zeros_like(Wh); dbh = np.zeros_like(bh)

            for step in reversed(range(d)):
                z = zs[step]
                r = rs[step]
                h_tilde = h_tildes[step]
                h_prev = hs[step]
                h_cur = hs[step + 1]
                concat_z = concat_zs[step]
                concat_r = concat_hs[step]
                x_emb = x_embs[step]

                # dh = (1-z)*dh_next + z*dh_tilde
                dh_tilde = dh * z
                dz = dh * (h_tilde - h_prev)

                # tanh backward
                dh_tilde_raw = dh_tilde * (1 - h_tilde * h_tilde)
                dWh += concat_r.T @ dh_tilde_raw
                dbh += dh_tilde_raw.sum(axis=0)
                dconcat_r = dh_tilde_raw @ Wh.T
                dx_emb_h = dconcat_r[:, :E]
                drh = dconcat_r[:, E:]

                # r * h_prev
                dr = drh * h_prev
                dh += drh * r

                # sigmoid backward for r
                dr_raw = dr * r * (1 - r)
                dWr += concat_rs[step].T @ dr_raw
                dbr += dr_raw.sum(axis=0)
                dconcat_r2 = dr_raw @ Wr.T
                dx_emb_r = dconcat_r2[:, :E]
                dh += dconcat_r2[:, E:]

                # z gate
                dz_raw = dz * z * (1 - z)
                dWz += concat_zs[step].T @ dz_raw
                dbz += dz_raw.sum(axis=0)
                dconcat_z = dz_raw @ Wz.T
                dx_emb_z = dconcat_z[:, :E]
                dh += dconcat_z[:, E:]

                # Accumulate embedding grads
                dx_emb = dx_emb_h + dx_emb_r + dx_emb_z
                np.add.at(dEmb, xb[:, step], dx_emb)

            # L2 regularization grads
            for p, dp in zip(params, [dEmb, dWz, dWr, dWh, dbz, dbr, dbh, dWout, dbout]):
                dp += L2 * p

            # Gradient clipping
            grads = [dEmb, dWz, dWr, dWh, dbz, dbr, dbh, dWout, dbout]
            total_norm = math.sqrt(sum(np.sum(g * g) for g in grads))
            if total_norm > CLIP:
                scale = CLIP / total_norm
                for g in grads:
                    g *= scale

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights
    # Magic: 'GRU1' = 0x31555247
    # Layout: int32 magic, d, E, H, C
    # float32: Emb[C,E], Wz[D,H], Wr[D,H], Wh[D,H], bz[H], br[H], bh[H], Wout[H,C], bout[C]
    D = E + H
    header = struct.pack("<5i", 0x31555247, d, E, H, C)
    blob = header
    for arr in [Emb, Wz, Wr, Wh, bz, br, bh, Wout, bout]:
        blob += arr.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(blob)


if __name__ == "__main__":
    main()
```
```c
/* label-gru inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index 0..64).
 * Weights format (little-endian):
 *   int32 magic=0x31555247 ('GRU1'), d, E, H, C
 *   float32 Emb[C][E], Wz[d][H], Wr[d][H], Wh[d][H], bz[H], br[H], bh[H], Wout[H][C], bout[C]
 *   where d = E+H (concat dim).
 */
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x31555247) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d != 16 || E != 64 || H != 128) {
        fprintf(stderr, "unexpected dims: d=%d E=%d H=%d C=%d\n", d, E, H, C); return 3;
    }
    int D = E + H;
    size_t expected = 20 +
        (size_t)C * E * 4 +
        3 * (size_t)D * H * 4 +
        3 * (size_t)H * 4 +
        (size_t)H * C * 4 +
        (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *Emb = p; p += C * E;
    const float *Wz = p; p += D * H;
    const float *Wr = p; p += D * H;
    const float *Wh = p; p += D * H;
    const float *bz = p; p += H;
    const float *br = p; p += H;
    const float *bh = p; p += H;
    const float *Wout = p; p += H * C;
    const float *bout = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = (float *)calloc(H, sizeof(float));
    float *concat = (float *)malloc(D * sizeof(float));
    float *logits = (float *)malloc(C * sizeof(float));
    float *x_emb = (float *)malloc(E * sizeof(float));
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            uint8_t ch = xi[step];
            const float *e = Emb + (size_t)ch * E;
            memcpy(x_emb, e, E * sizeof(float));
            memcpy(concat, x_emb, E * sizeof(float));
            memcpy(concat + E, h, H * sizeof(float));

            // z = sigmoid(concat @ Wz + bz)
            float z[H];
            for (int j = 0; j < H; j++) {
                float sum = bz[j];
                for (int k = 0; k < D; k++) sum += concat[k] * Wz[(size_t)k * H + j];
                z[j] = sigmoidf(sum);
            }

            // r = sigmoid(concat @ Wr + br)
            float r[H];
            for (int j = 0; j < H; j++) {
                float sum = br[j];
                for (int k = 0; k < D; k++) sum += concat[k] * Wr[(size_t)k * H + j];
                r[j] = sigmoidf(sum);
            }

            // concat_r = [x_emb; r * h]
            float concat_r[D];
            memcpy(concat_r, x_emb, E * sizeof(float));
            for (int j = 0; j < H; j++) concat_r[E + j] = r[j] * h[j];

            // h_tilde = tanh(concat_r @ Wh + bh)
            float h_tilde[H];
            for (int j = 0; j < H; j++) {
                float sum = bh[j];
                for (int k = 0; k < D; k++) sum += concat_r[k] * Wh[(size_t)k * H + j];
                h_tilde[j] = tanhf(sum);
            }

            // h = (1-z)*h + z*h_tilde
            for (int j = 0; j < H; j++) h[j] = (1.0f - z[j]) * h[j] + z[j] * h_tilde[j];
        }

        // logits = h @ Wout + bout
        for (int c = 0; c < C; c++) {
            float sum = bout[c];
            for (int j = 0; j < H; j++) sum += h[j] * Wout[(size_t)j * C + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(h); free(concat); free(logits); free(x_emb); free(wb); if (x) free(x);
    return 0;
}
```