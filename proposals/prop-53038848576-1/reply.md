```hypothesis
Family: label-rbfproto (RBF prototype network). Selects M=8 prototypes per class via seeded random sampling, computes RBF features exp(-gamma||x-p||^2), trains linear classifier on top. Exploits optdigits' cluster structure per digit; data-dependent prototypes beat random Fourier features (rff: 0.9822). Expects >0.985 accuracy at ~6000 insn/item. Fails if <0.975 or >15k insn.
```
```python
"""label-rbfproto: RBF prototype network for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Picks M prototypes/class via random sampling (fixed seed), learns gamma on tuning split (last 20%),
trains linear layer on RBF features with Adam (lr=3e-3, L2=1e-4, batch=64, epochs<=100).
Exports: magic 0x52424650, d, M, C, gamma, proto[K][d], W[K][C], b[C] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

M_PER_CLASS = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
GAMMA_CANDS = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]
    assert d == 64 and C == 10

    # tuning split: last 20%
    n_tune = n // 5
    idx_tr = np.arange(n - n_tune)
    idx_tu = np.arange(n - n_tune, n)
    X_tr, y_tr = X[idx_tr], y[idx_tr]
    X_tu, y_tu = X[idx_tu], y[idx_tu]
    n_tr = X_tr.shape[0]

    rng = np.random.default_rng(SEED)

    # select prototypes per class (fixed seed, deterministic)
    K = M_PER_CLASS * C
    protos = np.zeros((K, d), dtype=np.float32)
    for c in range(C):
        xc = X_tr[y_tr == c]
        if len(xc) == 0:
            continue
        # pick M_PER_CLASS random samples from this class
        sel = rng.choice(len(xc), size=M_PER_CLASS, replace=len(xc) < M_PER_CLASS)
        protos[c * M_PER_CLASS:(c + 1) * M_PER_CLASS] = xc[sel].astype(np.float32)

    # precompute squared norms of prototypes
    proto_norms = np.sum(protos * protos, axis=1, dtype=np.float32)

    def rbf_feats(Xb):
        # Xb: (m, d) float32
        Xb = Xb.astype(np.float32)
        x_norms = np.sum(Xb * Xb, axis=1, keepdims=True)  # (m,1)
        # dist2 = x_norms + proto_norms - 2 * Xb @ protos.T
        dist2 = x_norms + proto_norms - 2.0 * (Xb @ protos.T)
        return dist2  # (m, K), will apply exp(-gamma * dist2) per gamma

    # tune gamma on tuning split
    dist2_tu = rbf_feats(X_tu)
    best_gamma, best_acc = GAMMA_CANDS[0], -1.0
    for gamma in GAMMA_CANDS:
        phi_tu = np.exp(-gamma * dist2_tu).astype(np.float32)
        # quick linear probe: few epochs of Adam
        W = np.zeros((K, C), dtype=np.float32)
        b = np.zeros(C, dtype=np.float32)
        params = [W, b]
        state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
        t = 0
        for _ in range(min(20, math.ceil(SAMPLES / n_tr))):  # few epochs for tuning
            order = rng.permutation(n_tr)
            for s in range(0, n_tr, BATCH):
                idx = order[s:s + BATCH]
                phi_b = np.exp(-gamma * rbf_feats(X_tr[idx])).astype(np.float32)
                yy = y_tr[idx]
                S = phi_b @ W + b
                S -= S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                g = (P / len(yy)).astype(np.float32)
                grad_W = phi_b.T @ g + L2 * W
                grad_b = g.sum(0)
                t += 1
                for i, (p, gr) in enumerate(zip(params, [grad_W, grad_b])):
                    m, v = state[i]
                    m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                    p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        # eval on tuning
        S_tu = phi_tu @ W + b
        pred = S_tu.argmax(axis=1)
        acc = (pred == y_tu).mean()
        if acc > best_acc:
            best_acc, best_gamma = acc, gamma

    # train on full data with best_gamma
    dist2_all = rbf_feats(X)
    phi_all = np.exp(-best_gamma * dist2_all).astype(np.float32)

    W = np.zeros((K, C), dtype=np.float32)
    b = np.zeros(C, dtype=np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            phi_b = phi_all[idx]
            yy = y[idx]
            S = phi_b @ W + b
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grad_W = phi_b.T @ g + L2 * W
            grad_b = g.sum(0)
            t += 1
            for i, (p, gr) in enumerate(zip(params, [grad_W, grad_b])):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # export weights
    # magic, d, M, C, gamma, protos[K*d], W[K*C], b[C]
    magic = 0x52424650  # 'PFRB' little-endian
    hdr = struct.pack("<5i f", magic, d, M_PER_CLASS, C, K, best_gamma)
    out = hdr + protos.astype("<f4").tobytes() + W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-rbfproto infer: ./infer weights.bin in.rec N
 * Input record: d bytes (64). Output record: 1 byte class (0..9).
 * Weights format: magic(0x52424650), d, M, C, K, gamma, proto[K][d], W[K][C], b[C] (all float32 LE). */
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
    if (nw < 24) { fprintf(stderr, "bad weights: too small\n"); return 3; }
    int32_t *hdi = (int32_t *)wb;
    float *hdf = (float *)(wb + 20);
    if (hdi[0] != 0x52424650) { fprintf(stderr, "bad weights: magic\n"); return 3; }
    int d = hdi[1], M = hdi[2], C = hdi[3], K = hdi[4];
    float gamma = hdf[0];
    if (d != 64 || C != 10 || M != 8 || K != 80) { fprintf(stderr, "bad weights: dims\n"); return 3; }
    size_t exp = 24 + (size_t)K * d * 4 + (size_t)K * C * 4 + (size_t)C * 4;
    if (nw != (long)exp) { fprintf(stderr, "bad weights: size %ld != %zu\n", nw, exp); return 3; }

    const float *proto = hdf + 1;
    const float *W = proto + (size_t)K * d;
    const float *b = W + (size_t)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *dist2 = malloc(sizeof(float) * K);
    float *phi = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // compute squared distances to all prototypes
        for (int p = 0; p < K; p++) {
            float sum = 0.0f;
            const float *pp = proto + (size_t)p * d;
            for (int j = 0; j < d; j++) {
                float diff = (float)xi[j] - pp[j];
                sum += diff * diff;
            }
            dist2[p] = sum;
        }
        // RBF features
        for (int p = 0; p < K; p++) phi[p] = expf(-gamma * dist2[p]);
        // linear scores
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int p = 0; p < K; p++) {
            float ph = phi[p];
            const float *wp = W + (size_t)p * C;
            for (int c = 0; c < C; c++) scores[c] += ph * wp[c];
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```