```hypothesis
Family: label-ensdist — ensemble-to-student distillation. Train 5 small ReLU MLPs (H=64, seeds 1–5) on the
z-scored 64 pixel counts, average their softmax outputs, temperature-sharpen the averaged logits (T=2),
then train one compact student MLP (H=32) on those soft targets. Export the student in the standard
table format (MAGIC 0x54424C31), so inference is one 64→32→10 network.
Why: bagged soft targets act as a regularizer and label smoother; distilled ensembles consistently land
between the single net and the ensemble. On optdigits, single nets reach ~0.977–0.986, so a distilled
student should beat label-gbdt (0.9791) while costing ~like label-mlp16 (~8.7k Ir/item, far below
gbdt's 41.7k). All 6 fits fit easily in 20 min (n=2867, tiny matrices), fully seeded → byte-identical.
Falsifier: if the student's dev accuracy ≤ label-gbdt's 0.9791 (or distillation collapses to the single-net
level), the soft-target gain is not real here and the family fails its goal.
```

```python
"""label-ensdist: ensemble-to-student distillation for fixed-size byte label tasks.
Train K=5 H=64 ReLU MLPs (seeds 1..5) on card-encoded features, average their softmaxes,
temperature-sharpen the mean logits (T=2), and distill into one H=32 student trained on the
soft targets. Weights are the student only, in table format MAGIC 0x54424C31:
int32 magic, d, H, C; float32 T[d][256][W], b1[W], then if H: W2[H][C], b2[C] (W=H).
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed-fixed, single thread)"""
import json, math, struct, sys

import numpy as np

ENS_H, STU_H = 64, 32
LR, L2, BATCH = 3e-3, 1e-4, 64
SAMPLES, MAX_EPOCHS = 600000, 100          # ensemble members
STU_SAMPLES, STU_MAX_EPOCHS = 1200000, 200 # student (soft targets need more passes)
TEMP = 2.0
ENS_SEEDS = (1, 2, 3, 4, 5)
STU_SEED = 11


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def softmax(S):
    S = S - S.max(axis=1, keepdims=True)
    P = np.exp(S)
    P /= P.sum(axis=1, keepdims=True)
    return P


def fit(Z, Tgt, H, seed, max_epochs, samples):
    """Train one model on soft targets Tgt (n,C), rows sum to 1. Returns params."""
    n, k = Z.shape
    C = Tgt.shape[1]
    rng = np.random.default_rng(seed)
    if H:
        W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32); b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32); b2 = np.zeros(C, np.float32)
        params = [W1, b1, W2, b2]
    else:
        W1 = np.zeros((k, C), np.float32); b1 = np.zeros(C, np.float32)
        params = [W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(max_epochs, math.ceil(samples / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, tt = Z[idx], Tgt[idx]
            def sg(S):
                P = softmax(S)
                P -= tt
                return (P / len(tt)).astype(np.float32)
            if H:
                a = z @ W1 + b1; h = np.maximum(a, 0); g = sg(h @ W2 + b2)
                gh = (g @ W2.T) * (a > 0)
                grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            else:
                g = sg(z @ W1 + b1)
                grads = [z.T @ g + L2 * W1, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return params


def predict(Z, params, H):
    W1, b1 = params[0], params[1]
    if H:
        W2, b2 = params[2], params[3]
        h = np.maximum(Z @ W1 + b1, 0)
        return softmax(h @ W2 + b2)
    return softmax(Z @ W1 + b1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X.shape
    # ordinal z-score encoding per the card's per-byte types
    enc = []
    for j in range(d):
        v = X[:, j].astype(np.float64)
        mu, sd = v.mean(), v.std() or 1.0
        enc.append(((np.arange(256) - mu) / sd)[:, None])
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)

    onehot = np.zeros((n, C), np.float32)
    onehot[np.arange(n), y] = 1.0

    # ensemble of hard-target members
    P = np.zeros((n, C), np.float64)
    for seed in ENS_SEEDS:
        P += predict(Z, fit(Z, onehot, ENS_H, seed, MAX_EPOCHS, SAMPLES), ENS_H)
    P /= len(ENS_SEEDS)
    P = np.clip(P, 1e-12, 1.0)

    # temperature-sharpened mean logits as soft targets
    L = np.log(P) / TEMP
    L -= L.max(axis=1, keepdims=True)
    Q = np.exp(L); Q /= Q.sum(axis=1, keepdims=True)
    Q = (0.9 * Q + 0.1 * onehot).astype(np.float32)  # a little truth anchoring
    Q /= Q.sum(axis=1, keepdims=True)

    # student distilled on soft targets
    sp = fit(Z, Q, STU_H, STU_SEED, STU_MAX_EPOCHS, STU_SAMPLES)
    W1, b1, W2, b2 = sp

    off, T = 0, []
    for E in enc:
        T.append((E.astype(np.float32) @ W1[off:off + E.shape[1]]).astype(np.float32)); off += E.shape[1]
    out = (struct.pack("<4i", 0x54424C31, d, STU_H, C)
           + np.stack(T).astype("<f4").tobytes() + b1.astype("<f4").tobytes()
           + W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-ensdist inference: student table-net, format MAGIC 0x54424C31 (see train.py).
 * ./infer weights.bin in.rec N  — reads N records, writes N one-byte class records. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (nw < 16 || hd[0] != 0x54424C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], W = H ? H : C;
    if (C < 1 || C > 256 || H < 0 ||
        nw != 16 + 4L * ((long)d * 256 * W + W + (H ? (long)H * C + C : 0))) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4), *b1 = T + (long)d * 256 * W, *W2 = b1 + W, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * W), *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int w = 0; w < W; w++) acc[w] = b1[w];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * W;
            for (int w = 0; w < W; w++) acc[w] += t[w];
        }
        const float *sc = acc;
        if (H) {
            for (int c = 0; c < C; c++) s[c] = b2[c];
            for (int u = 0; u < H; u++) {
                float h = acc[u] > 0.0f ? acc[u] : 0.0f;
                for (int c = 0; c < C; c++) s[c] += h * W2[(long)u * C + c];
            }
            sc = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```