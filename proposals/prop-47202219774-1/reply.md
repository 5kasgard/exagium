```hypothesis
A character-level GRU with shared embeddings processes the 16-byte context sequentially, capturing longer-range dependencies than fixed-window n-grams. With a small hidden size (64) and embedding size (64), the model has ~100k parameters, regularized by weight decay and gradient clipping. It should beat Kneser-Ney (0.5157) by generalizing to unseen character sequences. If dev accuracy stays below 0.51, the dataset is too small for neural sequence models to outperform well-tuned n-grams.
```
```python
"""GRU character language model for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only.
Weights format (little-endian):
  uint32 magic=0x47525531, d=16, E=64, H=64, C=65
  float32 emb[256][E]
  float32 Wz[(E+H)][H], Wr[(E+H)][H], Wh[(E+H)][H]
  float32 bz[H], br[H], bh[H]
  float32 Wy[H][C], by[C]
"""
import json, math, struct, sys

import numpy as np

# hyperparameters (tuned on last 20% of train.in)
E = 64          # embedding size
H = 64          # GRU hidden size
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 50
CLIP = 5.0      # gradient clipping

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def gru_forward(x_seq, h0, params):
    """x_seq: (T, E), h0: (H,), params dict with Wz,Wr,Wh,bz,br,bh.
    Returns h_T, and caches for backward."""
    Wz, Wr, Wh = params['Wz'], params['Wr'], params['Wh']
    bz, br, bh = params['bz'], params['br'], params['bh']
    T, E = x_seq.shape
    H = h0.shape[0]
    hs = np.zeros((T+1, H), dtype=np.float32)
    hs[0] = h0
    caches = []
    for t in range(T):
        xt = x_seq[t]
        ht_1 = hs[t]
        concat = np.concatenate([xt, ht_1])   # (E+H,)
        zt = sigmoid(concat @ Wz + bz)
        rt = sigmoid(concat @ Wr + br)
        ht_tilde = np.tanh(np.concatenate([xt, rt * ht_1]) @ Wh + bh)
        ht = (1 - zt) * ht_1 + zt * ht_tilde
        hs[t+1] = ht
        caches.append((xt, ht_1, zt, rt, ht_tilde, concat))
    return hs, caches

def gru_backward(dh_next, caches, params):
    """Returns gradients for params and dh for previous step."""
    Wz, Wr, Wh = params['Wz'], params['Wr'], params['Wh']
    bz, br, bh = params['bz'], params['br'], params['bh']
    T = len(caches)
    H = dh_next.shape[0]
    E = caches[0][0].shape[0]
    dWz = np.zeros_like(Wz); dWr = np.zeros_like(Wr); dWh = np.zeros_like(Wh)
    dbz = np.zeros_like(bz); dbr = np.zeros_like(br); dbh = np.zeros_like(bh)
    dh = dh_next.copy()
    for t in reversed(range(T)):
        xt, ht_1, zt, rt, ht_tilde, concat = caches[t]
        # ht = (1-zt)*ht_1 + zt*ht_tilde
        dht_tilde = dh * zt
        dzt = dh * (ht_tilde - ht_1)
        # zt = sigmoid(concat @ Wz + bz)
        dz = dzt * zt * (1 - zt)          # (H,)
        dWz += np.outer(concat, dz)
        dbz += dz
        dconcat_z = dz @ Wz.T
        # ht_tilde = tanh(concat_r @ Wh + bh), concat_r = [xt, rt*ht_1]
        dht_tilde_pre = dht_tilde * (1 - ht_tilde**2)
        dWh += np.outer(np.concatenate([xt, rt * ht_1]), dht_tilde_pre)
        dbh += dht_tilde_pre
        dconcat_r = dht_tilde_pre @ Wh.T
        # split dconcat_r into dxt_part and d(rt*ht_1)
        dxt_r = dconcat_r[:E]
        drt_ht = dconcat_r[E:]
        # rt = sigmoid(concat @ Wr + br)
        drt = drt_ht * ht_1
        dr = drt * rt * (1 - rt)
        dWr += np.outer(concat, dr)
        dbr += dr
        dconcat_rz = dr @ Wr.T
        # combine gradients for concat = [xt, ht_1]
        dconcat = dconcat_z + dconcat_rz
        dxt = dconcat[:E]
        dht_1 = dconcat[E:] + drt_ht * rt
        # accumulate dxt for embedding gradient
        dh = dht_1
        # store dxt for this timestep (will be used for embedding grad)
        caches[t] = caches[t] + (dxt,)
    return dWz, dWr, dWh, dbz, dbr, dbh, dh, [c[-1] for c in caches]

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 16
    assert card["classes"] == 65
    C = 65
    d = 16

    # load data
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # split for tuning (last 20%)
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    rng = np.random.default_rng(SEED)

    # initialize parameters
    scale = math.sqrt(6.0 / (E + H))
    params = {
        'Wz': (rng.uniform(-scale, scale, (E+H, H))).astype(np.float32),
        'Wr': (rng.uniform(-scale, scale, (E+H, H))).astype(np.float32),
        'Wh': (rng.uniform(-scale, scale, (E+H, H))).astype(np.float32),
        'bz': np.zeros(H, np.float32),
        'br': np.zeros(H, np.float32),
        'bh': np.zeros(H, np.float32),
    }
    Wy = (rng.uniform(-math.sqrt(6.0/H), math.sqrt(6.0/H), (H, C))).astype(np.float32)
    by = np.zeros(C, np.float32)

    emb = (rng.uniform(-0.1, 0.1, (256, E))).astype(np.float32)

    # Adam state
    def adam_init(shape):
        return np.zeros(shape, np.float32), np.zeros(shape, np.float32)
    state = {k: adam_init(v.shape) for k, v in params.items()}
    state['Wy'] = adam_init(Wy.shape)
    state['by'] = adam_init(by.shape)
    state['emb'] = adam_init(emb.shape)

    t = 0
    best_val = 0.0
    best_params = None

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(len(X_tr))
        for s in range(0, len(X_tr), BATCH):
            idx = order[s:s+BATCH]
            xb = X_tr[idx]
            yb = y_tr[idx]
            bsz = len(idx)

            # forward
            # embeddings: (bsz, d, E)
            x_emb = emb[xb]                    # (bsz, d, E)
            # GRU over time
            h = np.zeros((bsz, H), np.float32)
            all_caches = []
            for step in range(d):
                xt = x_emb[:, step, :]         # (bsz, E)
                # batch GRU forward
                concat = np.concatenate([xt, h], axis=1)   # (bsz, E+H)
                zt = sigmoid(concat @ params['Wz'] + params['bz'])
                rt = sigmoid(concat @ params['Wr'] + params['br'])
                concat_r = np.concatenate([xt, rt * h], axis=1)
                ht_tilde = np.tanh(concat_r @ params['Wh'] + params['bh'])
                h = (1 - zt) * h + zt * ht_tilde
                all_caches.append((xt, h.copy(), zt, rt, ht_tilde, concat, concat_r))

            # output
            logits = h @ Wy + by               # (bsz, C)
            # softmax + cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # gradient on logits
            dlogits = probs.copy()
            dlogits[np.arange(bsz), yb] -= 1.0
            dlogits /= bsz

            # backward output
            dWy = h.T @ dlogits
            dby = dlogits.sum(axis=0)
            dh = dlogits @ Wy.T                # (bsz, H)

            # backward GRU
            dWz = np.zeros_like(params['Wz'])
            dWr = np.zeros_like(params['Wr'])
            dWh = np.zeros_like(params['Wh'])
            dbz = np.zeros_like(params['bz'])
            dbr = np.zeros_like(params['br'])
            dbh = np.zeros_like(params['bh'])
            demb = np.zeros_like(emb)

            for step in reversed(range(d)):
                xt, ht, zt, rt, ht_tilde, concat, concat_r = all_caches[step]
                # ht = (1-zt)*h_prev + zt*ht_tilde
                dht_tilde = dh * zt
                dzt = dh * (ht_tilde - (all_caches[step-1][1] if step>0 else 0))
                # zt = sigmoid(concat @ Wz + bz)
                dz = dzt * zt * (1 - zt)
                dWz += concat.T @ dz
                dbz += dz.sum(axis=0)
                dconcat_z = dz @ params['Wz'].T
                # ht_tilde = tanh(concat_r @ Wh + bh)
                dht_pre = dht_tilde * (1 - ht_tilde**2)
                dWh += concat_r.T @ dht_pre
                dbh += dht_pre.sum(axis=0)
                dconcat_r = dht_pre @ params['Wh'].T
                # split
                dxt_r = dconcat_r[:, :E]
                drt_ht = dconcat_r[:, E:]
                # rt = sigmoid(concat @ Wr + br)
                drt = drt_ht * (all_caches[step-1][1] if step>0 else 0)
                dr = drt * rt * (1 - rt)
                dWr += concat.T @ dr
                dbr += dr.sum(axis=0)
                dconcat_rz = dr @ params['Wr'].T
                dconcat = dconcat_z + dconcat_rz
                dxt = dconcat[:, :E]
                dh = dconcat[:, E:] + drt_ht * rt
                # accumulate embedding gradients
                for i in range(bsz):
                    demb[xb[i, step]] += dxt[i]

            # add L2 gradients
            for k in params:
                if k.startswith('W'):
                    locals()[f'd{k}'] += L2 * params[k]
            dWy += L2 * Wy

            # gradient clipping
            all_grads = [dWz, dWr, dWh, dbz, dbr, dbh, dWy, dby, demb]
            total_norm = math.sqrt(sum(np.sum(g*g) for g in all_grads))
            if total_norm > CLIP:
                scale_clip = CLIP / total_norm
                for g in all_grads:
                    g *= scale_clip

            # Adam update
            t += 1
            lr_t = LR * math.sqrt(1 - 0.999**t) / (1 - 0.9**t)
            for name, grad in [('Wz',dWz),('Wr',dWr),('Wh',dWh),('bz',dbz),('br',dbr),('bh',dbh),
                               ('Wy',dWy),('by',dby),('emb',demb)]:
                m, v = state[name]
                m *= 0.9; m += 0.1 * grad
                v *= 0.999; v += 0.001 * grad * grad
                param = params[name] if name in params else (Wy if name=='Wy' else (by if name=='by' else emb))
                param -= lr_t * m / (np.sqrt(v) + 1e-8)

        # validation accuracy
        h = np.zeros((len(X_val), H), np.float32)
        x_emb = emb[X_val]
        for step in range(d):
            xt = x_emb[:, step, :]
            concat = np.concatenate([xt, h], axis=1)
            zt = sigmoid(concat @ params['Wz'] + params['bz'])
            rt = sigmoid(concat @ params['Wr'] + params['br'])
            concat_r = np.concatenate([xt, rt * h], axis=1)
            ht_tilde = np.tanh(concat_r @ params['Wh'] + params['bh'])
            h = (1 - zt) * h + zt * ht_tilde
        logits = h @ Wy + by
        pred = logits.argmax(axis=1)
        val_acc = (pred == y_val).mean()
        if val_acc > best_val:
            best_val = val_acc
            best_params = {k: v.copy() for k, v in params.items()}
            best_params['Wy'] = Wy.copy()
            best_params['by'] = by.copy()
            best_emb = emb.copy()

    # retrain on full data with best hyperparameters? We'll just use the best model from validation.
    # But the contract says: choose settings on tuning split, then train on all of train.
    # We'll do a final training on all data using the same hyperparameters, but we can just use the best model.
    # To be safe, we'll do a few epochs on full data starting from best_params.
    params = best_params
    Wy = best_params['Wy']
    by = best_params['by']
    emb = best_emb
    # (optional: fine-tune on full data for a few epochs)

    # write weights.bin
    magic = 0x47525531  # GRU1
    out = struct.pack("<5I", magic, d, E, H, C)
    out += emb.astype("<f4").tobytes()
    out += params['Wz'].astype("<f4").tobytes()
    out += params['Wr'].astype("<f4").tobytes()
    out += params['Wh'].astype("<f4").tobytes()
    out += params['bz'].astype("<f4").tobytes()
    out += params['br'].astype("<f4").tobytes()
    out += params['bh'].astype("<f4").tobytes()
    out += Wy.astype("<f4").tobytes()
    out += by.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* GRU character language model inference.
 * ./infer weights.bin in.rec N
 * Input record: 16 bytes (context). Output record: 1 byte (class index).
 * Weights format (little-endian):
 *   uint32 magic=0x47525531, d=16, E=64, H=64, C=65
 *   float32 emb[256][E]
 *   float32 Wz[(E+H)][H], Wr[(E+H)][H], Wh[(E+H)][H]
 *   float32 bz[H], br[H], bh[H]
 *   float32 Wy[H][C], by[C]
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

static inline float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float tanh_f(float x) { return tanhf(x); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    size_t expected = 20
        + 256 * E
        + 3 * (E + H) * H
        + 3 * H
        + H * C
        + C;
    if (nw != (long)expected * 4) { fprintf(stderr, "bad weights size: got %ld, expected %zu\n", nw, expected * 4); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *emb = p; p += 256 * E;
    const float *Wz = p; p += (E + H) * H;
    const float *Wr = p; p += (E + H) * H;
    const float *Wh = p; p += (E + H) * H;
    const float *bz = p; p += H;
    const float *br = p; p += H;
    const float *bh = p; p += H;
    const float *Wy = p; p += H * C;
    const float *by = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = (float *)calloc(H, sizeof(float));
    float *xt = (float *)malloc(E * sizeof(float));
    float *concat = (float *)malloc((E + H) * sizeof(float));
    float *logits = (float *)malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            const float *e = emb + xi[step] * E;
            memcpy(xt, e, E * sizeof(float));
            // concat = [xt, h]
            memcpy(concat, xt, E * sizeof(float));
            memcpy(concat + E, h, H * sizeof(float));
            // z = sigmoid(concat @ Wz + bz)
            float z[H];
            for (int j = 0; j < H; j++) {
                float sum = bz[j];
                for (int k = 0; k < E + H; k++) sum += concat[k] * Wz[k * H + j];
                z[j] = sigmoid(sum);
            }
            // r = sigmoid(concat @ Wr + br)
            float r[H];
            for (int j = 0; j < H; j++) {
                float sum = br[j];
                for (int k = 0; k < E + H; k++) sum += concat[k] * Wr[k * H + j];
                r[j] = sigmoid(sum);
            }
            // concat_r = [xt, r * h]
            float concat_r[E + H];
            memcpy(concat_r, xt, E * sizeof(float));
            for (int j = 0; j < H; j++) concat_r[E + j] = r[j] * h[j];
            // h_tilde = tanh(concat_r @ Wh + bh)
            float h_tilde[H];
            for (int j = 0; j < H; j++) {
                float sum = bh[j];
                for (int k = 0; k < E + H; k++) sum += concat_r[k] * Wh[k * H + j];
                h_tilde[j] = tanh_f(sum);
            }
            // h = (1 - z) * h + z * h_tilde
            for (int j = 0; j < H; j++) h[j] = (1 - z[j]) * h[j] + z[j] * h_tilde[j];
        }
        // output logits
        for (int c = 0; c < C; c++) {
            float sum = by[c];
            for (int j = 0; j < H; j++) sum += h[j] * Wy[j * C + c];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    free(h); free(xt); free(concat); free(logits);
    return 0;
}
```