```hypothesis
Factorization Machine (FM) on label-linear's encoded features: learns pairwise interactions via low-rank embeddings (rank 8) instead of full quadratic weights. Adult has 6 ordinal + 8 categorical features with moderate cardinalities; FM captures cross-feature effects (e.g., education × occupation) that linear models miss, with only ~2× parameters of linear. Beats label-linear (0.852) if interactions matter; fails if signal is purely additive or if rank is too small.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (rank tuned on last 20% of train.in)
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
RANK_CANDIDATES = [4, 8, 16]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def build_encoding(X, types):
    """Return (encoders, offsets, D) where encoders[j] maps byte->vector for feature j."""
    encoders = []
    offsets = []
    D = 0
    for j, t in enumerate(types):
        if t == "ordinal":
            v = X[:, j].astype(np.float64)
            mu, sd = v.mean(), v.std() or 1.0
            # encoder: 256 x 1
            enc = ((np.arange(256) - mu) / sd).astype(np.float32)[:, None]
            encoders.append(("ord", enc, mu, sd))
            offsets.append(D)
            D += 1
        else:
            vals = np.unique(X[:, j])
            mapping = np.full(256, 255, dtype=np.uint8)
            mapping[vals] = np.arange(len(vals), dtype=np.uint8)
            # encoder: 256 x card (one-hot)
            card = len(vals)
            enc = np.zeros((256, card), dtype=np.float32)
            enc[vals, np.arange(card)] = 1.0
            encoders.append(("cat", enc, mapping, card))
            offsets.append(D)
            D += card
    return encoders, offsets, D


def encode_batch(X, encoders, offsets, D):
    n = X.shape[0]
    Z = np.zeros((n, D), dtype=np.float32)
    for j, (typ, *rest) in enumerate(encoders):
        off = offsets[j]
        if typ == "ord":
            _, enc, _, _ = rest
            Z[:, off] = enc[X[:, j], 0]
        else:
            _, enc, mapping, card = rest
            idx = mapping[X[:, j]]
            valid = idx != 255
            Z[valid, off + idx[valid]] = 1.0
    return Z


def softmax_grad(logits, y):
    """logits: (n, C), y: (n,). Return grad (n, C)."""
    n, C = logits.shape
    P = np.exp(logits - logits.max(axis=1, keepdims=True))
    P /= P.sum(axis=1, keepdims=True)
    P[np.arange(n), y] -= 1.0
    return (P / n).astype(np.float32)


def fm_forward(Z, W, b, V):
    """Z: (n, D), W: (D, C), b: (C,), V: (C, D, k). Return logits (n, C)."""
    n, D = Z.shape
    C = W.shape[1]
    k = V.shape[2]
    # Linear part
    lin = Z @ W + b  # (n, C)
    # Interaction part per class
    inter = np.zeros((n, C), dtype=np.float32)
    Z_sq = Z * Z
    for c in range(C):
        Vc = V[c]  # (D, k)
        Vc_sq = Vc * Vc
        # (Z @ Vc) -> (n, k)
        ZV = Z @ Vc
        # (Z_sq @ Vc_sq) -> (n, k)
        ZV_sq = Z_sq @ Vc_sq
        # 0.5 * sum_k (ZV_k^2 - ZV_sq_k)
        inter[:, c] = 0.5 * np.sum(ZV * ZV - ZV_sq, axis=1)
    return lin + inter


def train_fm(Z, y, C, k, rng):
    n, D = Z.shape
    # Init
    W = (rng.uniform(-1, 1, (D, C)) * math.sqrt(6.0 / D)).astype(np.float32)
    b = np.zeros(C, np.float32)
    V = (rng.uniform(-1, 1, (C, D, k)) * math.sqrt(6.0 / (D * k))).astype(np.float32)
    params = [W, b, V]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # Forward
            logits = fm_forward(z, W, b, V)
            # Grad
            g = softmax_grad(logits, yy)  # (B, C)
            # Linear grads
            gW = z.T @ g + L2 * W
            gb = g.sum(0)
            # V grads
            gV = np.zeros_like(V)
            z_sq = z * z
            for c in range(C):
                Vc = V[c]
                ZV = z @ Vc  # (B, k)
                # d/dVc of 0.5 * sum (ZV^2 - z_sq @ Vc^2)
                # = ZV[:,:,None] * z[:,None,:] - (z_sq @ Vc)[:,None,:] * Vc[None,:,:]
                # ZV: (B,k), z: (B,D) -> outer: (B,D,k)
                term1 = ZV[:, :, None] * z[:, None, :]  # (B,k,D) -> transpose to (B,D,k)
                term1 = term1.transpose(0, 2, 1)
                # z_sq @ Vc: (B,k)
                zv_sq = z_sq @ Vc
                term2 = zv_sq[:, None, :] * Vc[None, :, :]  # (B,D,k)
                gVc = (term1 - term2).sum(0) + L2 * Vc
                gV[c] = gVc
            grads = [gW, gb, gV]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return W, b, V


def eval_acc(Z, y, W, b, V):
    logits = fm_forward(Z, W, b, V)
    pred = logits.argmax(1)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    types = card["input"]["types"]

    # Split: last 20% for tuning
    n = len(X)
    split = int(0.8 * n)
    X_tr, X_te = X[:split], X[split:]
    y_tr, y_te = y[:split], y[split:]

    # Build encoding on full train (as per card: choose settings on tuning, then train on all)
    encoders, offsets, D = build_encoding(X, types)
    Z_tr = encode_batch(X_tr, encoders, offsets, D)
    Z_te = encode_batch(X_te, encoders, offsets, D)

    rng = np.random.default_rng(SEED)
    best_k, best_acc = 8, -1
    for k in RANK_CANDIDATES:
        W, b, V = train_fm(Z_tr, y_tr, C, k, rng)
        acc = eval_acc(Z_te, y_te, W, b, V)
        if acc > best_acc:
            best_acc, best_k = acc, k

    # Retrain on full train with best_k
    Z_full = encode_batch(X, encoders, offsets, D)
    rng = np.random.default_rng(SEED)
    W, b, V = train_fm(Z_full, y, C, best_k, rng)

    # Serialize weights
    # Magic: 0x464D31 ("FM1"), d, D, k, C
    # Then per feature: type (0=ord,1=cat), then params
    # Then W [D,C], b [C], V [C,D,k] all float32 LE
    out = bytearray()
    out += struct.pack("<5i", 0x464D31, X.shape[1], D, best_k, C)
    for typ, *rest in encoders:
        if typ == "ord":
            _, _, mu, sd = rest
            out += struct.pack("<bff", 0, mu, sd)
        else:
            _, _, mapping, card = rest
            out += struct.pack("<bH", 1, card)
            out += mapping.tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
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

typedef struct {
    int type;          // 0=ordinal, 1=categorical
    float mu, sd;      // ordinal
    int card;          // categorical
    unsigned char *map; // 256 bytes, 255=unseen
    int offset;        // start index in Z
} Feature;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }

    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x464D31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], D = hd[2], k = hd[3], C = hd[4];
    if (d <= 0 || D <= 0 || k <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }

    unsigned char *p = wb + 20;
    Feature *feat = calloc(d, sizeof(Feature));
    for (int j = 0; j < d; j++) {
        feat[j].type = *p++;
        feat[j].offset = 0; // will fill after
        if (feat[j].type == 0) {
            if (p + 8 > wb + nw) { fprintf(stderr, "truncated ord\n"); return 3; }
            feat[j].mu = *(float *)p; p += 4;
            feat[j].sd = *(float *)p; p += 4;
            feat[j].card = 1;
        } else {
            if (p + 2 > wb + nw) { fprintf(stderr, "truncated cat hdr\n"); return 3; }
            feat[j].card = *(uint16_t *)p; p += 2;
            if (p + 256 > wb + nw) { fprintf(stderr, "truncated map\n"); return 3; }
            feat[j].map = p; p += 256;
        }
    }
    // Compute offsets
    int off = 0;
    for (int j = 0; j < d; j++) {
        feat[j].offset = off;
        off += feat[j].card;
    }
    if (off != D) { fprintf(stderr, "D mismatch %d vs %d\n", off, D); return 3; }

    // Weights
    size_t need = (size_t)D * C + C + (size_t)C * D * k;
    if (p + need * 4 > wb + nw) { fprintf(stderr, "weights truncated\n"); return 3; }
    float *W = (float *)p; p += D * C * 4;
    float *b = (float *)p; p += C * 4;
    float *V = (float *)p; // [C][D][k]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *Z = calloc(D, sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *ZV = malloc(k * sizeof(float));
    float *ZV_sq = malloc(k * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }

        // Build Z
        memset(Z, 0, D * sizeof(float));
        for (int j = 0; j < d; j++) {
            int o = feat[j].offset;
            if (feat[j].type == 0) {
                Z[o] = (xi[j] - feat[j].mu) / feat[j].sd;
            } else {
                unsigned char idx = feat[j].map[xi[j]];
                if (idx != 255) Z[o + idx] = 1.0f;
            }
        }

        // Linear part
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int j = 0; j < D; j++) sum += Z[j] * W[j * C + c];
            logits[c] = sum;
        }

        // Interaction part
        for (int c = 0; c < C; c++) {
            memset(ZV, 0, k * sizeof(float));
            memset(ZV_sq, 0, k * sizeof(float));
            float *Vc = V + (size_t)c * D * k;
            for (int j = 0; j < D; j++) {
                float z = Z[j];
                if (z == 0.0f) continue;
                float z2 = z * z;
                float *Vcj = Vc + (size_t)j * k;
                for (int r = 0; r < k; r++) {
                    float v = Vcj[r];
                    ZV[r] += z * v;
                    ZV_sq[r] += z2 * v * v;
                }
            }
            float inter = 0.0f;
            for (int r = 0; r < k; r++) {
                float diff = ZV[r] * ZV[r] - ZV_sq[r];
                inter += 0.5f * diff;
            }
            logits[c] += inter;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```