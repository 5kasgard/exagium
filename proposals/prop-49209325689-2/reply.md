```hypothesis
Family: label-fm (Factorization Machine). Adult has mixed ordinal/categorical features where pairwise interactions (e.g., education×occupation, marital×sex) are known to matter. A degree-2 FM captures all pairwise interactions via low-rank latent vectors (k=4), adding only O(d·k) inference cost over linear. It should beat label-linear (0.8524) by modeling interactions while staying faster than label-mlp16 (2325 Ir/item). If dev accuracy ≤0.8524 or Ir/item ≥1500, the hypothesis fails.
```
```python
"""Factorization Machine for tabular label tasks: linear + pairwise interactions via latent vectors.
python3 -s -P train.py card.json train.in train.key weights.bin
Encoding: ordinal z-scored, categorical one-hot over training values (255=unseen per card).
Exported as per-byte lookup tables: int32 magic 0x464D3130, d, k, C; float32 linear[d][256][C], bias[C], latent[d][256][k][C].
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
L2_LATENT = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
K_CHOICES = [2, 4, 8]  # latent dims to try on tuning split


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def build_encoders(card, X):
    enc = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), np.float32)
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
    return enc


def encode(enc, X):
    return np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)


def fm_forward(Z_lin, Z_lat, W_lin, b_lin, V, C, k):
    """Z_lin: (n, d*256) one-hot expanded, Z_lat: (n, d*256, k) latent-expanded.
    Returns logits (n, C)."""
    n = Z_lin.shape[0]
    # linear part
    lin = Z_lin @ W_lin + b_lin  # (n, C)
    # interaction part: 0.5 * sum_f ( (sum_i v_if)^2 - sum_i v_if^2 )
    # Z_lat is (n, d*256, k), V is (d*256, k, C)
    # For each class c: sum_i Z_lat[i] * V[:,:,c] -> (n, k)
    inter = np.zeros((n, C), np.float32)
    for c in range(C):
        Vc = V[:, :, c]  # (d*256, k)
        sum_v = Z_lat @ Vc  # (n, k)
        sum_v2 = (Z_lat ** 2) @ (Vc ** 2)  # (n, k)
        inter[:, c] = 0.5 * np.sum(sum_v ** 2 - sum_v2, axis=1)
    return lin + inter


def sg(logits, y, C):
    S = logits - logits.max(axis=1, keepdims=True)
    P = np.exp(S)
    P /= P.sum(axis=1, keepdims=True)
    P[np.arange(len(y)), y] -= 1.0
    return (P / len(y)).astype(np.float32)  # (n, C)


def train_fm(Z_lin, Z_lat, y, C, k, rng, n_epochs):
    d256 = Z_lin.shape[1]
    W_lin = (rng.uniform(-1, 1, (d256, C)) * math.sqrt(6.0 / d256)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)
    V = (rng.uniform(-1, 1, (d256, k, C)) * math.sqrt(6.0 / (d256 * k))).astype(np.float32)
    params = [W_lin, b_lin, V]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = Z_lin.shape[0]
    for _ in range(n_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            zlin, zlat, yy = Z_lin[idx], Z_lat[idx], y[idx]
            logits = fm_forward(zlin, zlat, W_lin, b_lin, V, C, k)
            g = sg(logits, yy, C)  # (B, C)
            # grads
            gW_lin = zlin.T @ g + L2 * W_lin
            gb_lin = g.sum(0)
            # V grad: for each c, d/dV[:,:,c] 0.5 * sum_f ( (sum_i v_if)^2 - sum_i v_if^2 )
            # Let S = zlat @ Vc  (B, k),  S2 = (zlat^2) @ (Vc^2)  (B, k)
            # d/dVc = zlat.T @ (S * g[:,c][:,None]) - (zlat^2).T @ (Vc * g[:,c][:,None]) + L2_LATENT * Vc
            gV = np.zeros_like(V)
            for c in range(C):
                gc = g[:, c][:, None]  # (B, 1)
                Vc = V[:, :, c]  # (d256, k)
                S = zlat @ Vc  # (B, k)
                term1 = zlat.T @ (S * gc)  # (d256, k)
                term2 = (zlat ** 2).T @ (Vc * gc)  # (d256, k)
                gV[:, :, c] = term1 - term2 + L2_LATENT * Vc
            grads = [gW_lin, gb_lin, gV]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return W_lin, b_lin, V


def eval_acc(Z_lin, Z_lat, y, W_lin, b_lin, V, C, k):
    logits = fm_forward(Z_lin, Z_lat, W_lin, b_lin, V, C, k)
    pred = logits.argmax(1)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    rng = np.random.default_rng(SEED)

    # build encoders on all train (for final model), but also need tuning split
    n = len(X)
    tune_start = int(n * 0.8)
    # encoders must be fit on ALL train data (per card: "choose them there, then trains on all of train")
    enc = build_encoders(card, X)

    # expand to one-hot (linear) and latent (same one-hot, used for V)
    Z_lin_full = encode(enc, X)
    # Z_lat is same as Z_lin for latent part (each feature value has a k-vector)
    Z_lat_full = Z_lin_full  # (n, d*256) - we'll use it as selector for V

    # split for tuning
    Z_lin_tr, Z_lin_tune = Z_lin_full[:tune_start], Z_lin_full[tune_start:]
    Z_lat_tr, Z_lat_tune = Z_lat_full[:tune_start], Z_lat_full[tune_start:]
    y_tr, y_tune = y[:tune_start], y[tune_start:]

    n_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(y_tr)))

    best_k, best_acc = 4, -1.0
    for k in K_CHOICES:
        W_lin, b_lin, V = train_fm(Z_lin_tr, Z_lat_tr, y_tr, C, k, rng, n_epochs)
        acc = eval_acc(Z_lin_tune, Z_lat_tune, y_tune, W_lin, b_lin, V, C, k)
        if acc > best_acc:
            best_acc, best_k = acc, k
            best_params = (W_lin.copy(), b_lin.copy(), V.copy())

    # retrain on full data with best k
    W_lin, b_lin, V = train_fm(Z_lin_full, Z_lat_full, y, C, best_k, rng,
                               min(MAX_EPOCHS, math.ceil(SAMPLES / n)))

    # Export weights: magic, d, k, C; linear[d][256][C], bias[C], latent[d][256][k][C]
    # linear and latent are per original feature (d) and per byte value (256)
    # Need to map from expanded (d*256) back to (d, 256, ...)
    d256 = d * 256
    assert W_lin.shape[0] == d256 and V.shape[0] == d256
    linear_out = W_lin.reshape(d, 256, C).astype("<f4")
    latent_out = V.reshape(d, 256, best_k, C).astype("<f4")
    bias_out = b_lin.astype("<f4")

    out = struct.pack("<4i", 0x464D3130, d, best_k, C)
    out += linear_out.tobytes()
    out += bias_out.tobytes()
    out += latent_out.tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes. Output: 1 byte class index (argmax, first max wins).
 * Weights format: int32 magic=0x464D3130, d, k, C; float32 linear[d][256][C], bias[C], latent[d][256][k][C]. */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C < 1 || C > 256 || k < 1 || k > 32 || d < 1 || d > 256) {
        fprintf(stderr, "bad weights dims\n"); return 3;
    }
    long expected = 16L + 4L * ((long)d * 256 * C + C + (long)d * 256 * k * C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *linear = (const float *)(hd + 4);
    const float *bias = linear + (long)d * 256 * C;
    const float *latent = bias + C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *score = malloc(sizeof(float) * C);
    float *sum_v = malloc(sizeof(float) * C * k);
    float *sum_v2 = malloc(sizeof(float) * C * k);

    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }

        for (int c = 0; c < C; c++) {
            score[c] = bias[c];
            for (int f = 0; f < k; f++) {
                sum_v[c * k + f] = 0.0f;
                sum_v2[c * k + f] = 0.0f;
            }
        }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *lin_ptr = linear + ((long)j * 256 + v) * C;
            const float *lat_ptr = latent + ((long)j * 256 + v) * k * C;
            for (int c = 0; c < C; c++) {
                score[c] += lin_ptr[c];
                for (int f = 0; f < k; f++) {
                    float lf = lat_ptr[f * C + c];
                    sum_v[c * k + f] += lf;
                    sum_v2[c * k + f] += lf * lf;
                }
            }
        }

        for (int c = 0; c < C; c++) {
            float inter = 0.0f;
            for (int f = 0; f < k; f++) {
                float sv = sum_v[c * k + f];
                inter += sv * sv - sum_v2[c * k + f];
            }
            score[c] += 0.5f * inter;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```