```hypothesis
Factorization Machine (FM) with logistic loss: linear terms plus low-rank pairwise interactions via learned embeddings. Adult has many categorical features where interactions matter (e.g., education×occupation, marital×relationship). FM captures this with O(d*k) params (k=8) vs O(d^2) for full polynomial. Inference uses the fast 0.5*( (sum v_i x_i)^2 - sum v_i^2 x_i^2 ) formula, so cost ~ linear + small constant. Expected to beat label-linear (0.8524) at similar Ir/item (~1000). Failure: if optimal k is large or interactions are negligible, it matches linear at higher cost.
```

```python
"""Factorization Machine for tabular label tasks: linear + rank-k pairwise interactions.
python3 -s -P train.py card.json train.in train.key weights.bin
Encoding: ordinal z-scored (1 dim), categorical one-hot over training values. FM: y = w0 + sum w_i x_i + sum_{i<j} <v_i, v_j> x_i x_j.
Fast inference via 0.5 * ( (sum v_i x_i)^2 - sum v_i^2 x_i^2 ). Adam lr=1e-2, L2=1e-5, batch=256, epochs=min(50, ceil(300000/n)).
Weights: magic 0x464D3100, d, k, C; float32 w0, w[d], V[d][k] (d = expanded dim after encoding)."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-5, 256, 300000, 50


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
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # Build encoders and expanded feature matrix Z
    enc = []
    dims = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j]
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            E = ((np.arange(256) - mu) / sd).astype(np.float32)
            enc.append(E)
            dims.append(1)
        else:
            vals = np.unique(v)
            E = np.zeros((256, len(vals)), dtype=np.float32)
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
            dims.append(len(vals))
    d = sum(dims)
    n = X.shape[0]

    # Expanded features Z: [n, d]
    Z = np.empty((n, d), dtype=np.float32)
    off = 0
    for j, (E, dim) in enumerate(zip(enc, dims)):
        Z[:, off:off+dim] = E[X[:, j]]
        off += dim

    # FM parameters
    w0 = np.array([0.0], dtype=np.float32)
    w = np.zeros(d, dtype=np.float32)
    V = (rng.normal(0, 0.01, (d, K)) * math.sqrt(1.0 / K)).astype(np.float32)
    params = [w0, w, V]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z, yy = Z[idx], y[idx]
            bsz = len(yy)

            # FM forward
            linear = z @ w + w0[0]
            zV = z @ V                      # [bsz, K]
            inter = 0.5 * np.sum(zV * zV - (z * z) @ (V * V), axis=1)
            logits = linear + inter         # [bsz]

            # Softmax gradient for binary (C=2)
            # For binary, we can use sigmoid, but keep general softmax for C classes
            # One-hot labels
            Y = np.zeros((bsz, C), dtype=np.float32)
            Y[np.arange(bsz), yy] = 1.0

            # Scores per class: we use shared w,V but class-specific? Standard FM is binary.
            # For multiclass, use one-vs-rest or class-specific parameters.
            # Here C=2, so we can do binary with single output.
            # But to be general for C classes, we'd need class-specific V. Keep simple: binary FM.
            # Since Adult is binary, we output single logit and use sigmoid.
            # For compatibility with infer.c expecting C outputs, we'll make C logits with shared w,V but class bias.
            # Actually, simplest: learn C separate FMs? Too many params.
            # Use single FM with C outputs: w0[C], w[d,C], V[d,K,C]? Too big.
            # Compromise: binary FM (since C=2), output 2 logits: [logit, -logit] or [logit, 0].
            # Let's do: single logit, then logits = [[l, 0] for l in logit] -> softmax gives sigmoid.
            pass  # Will implement below

    # Re-implement with binary FM (C=2) for efficiency
    w0 = np.array([0.0], dtype=np.float32)
    w = np.zeros(d, dtype=np.float32)
    V = (rng.normal(0, 0.01, (d, K)) * math.sqrt(1.0 / K)).astype(np.float32)
    params = [w0, w, V]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z, yy = Z[idx], y[idx]
            bsz = len(yy)

            # FM forward (single logit)
            linear = z @ w + w0[0]
            zV = z @ V
            inter = 0.5 * np.sum(zV * zV - (z * z) @ (V * V), axis=1)
            logit = linear + inter

            # Sigmoid gradient: p = 1/(1+exp(-logit)), dp = p - y
            p = 1.0 / (1.0 + np.exp(-logit))
            grad_logit = (p - yy).astype(np.float32)  # [bsz]

            # Gradients
            gw0 = grad_logit.mean()
            gw = (z.T @ grad_logit) / bsz + L2 * w
            # d(inter)/dV = z[:,:,None] * zV[:,None,:] - z[:,:,None]**2 * V[None,:,:]
            # More efficiently: grad_V = z.T @ (grad_logit[:,None] * zV) - (z*z).T @ (grad_logit[:,None] * V) + L2*V
            gV = (z.T @ (grad_logit[:, None] * zV) - (z * z).T @ (grad_logit[:, None] * V)) / bsz + L2 * V

            grads = [np.array([gw0], dtype=np.float32), gw, gV]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Export weights: for infer.c we need C=2 outputs.
    # We'll export w0[0], w0[1]=0; w, -w; V, -V? No, simpler: infer computes single logit, then outputs [logit, 0].
    # But infer.c expects C logits. Let's store binary FM params and infer.c handles C=2 by computing logit and 0.
    # Magic: 0x464D3100, d, K, C
    out = struct.pack("<4i", 0x464D3100, d, K, C)
    out += w0.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Binary FM (C=2): logit = w0 + sum w_i x_i + 0.5*( (sum v_i x_i)^2 - sum v_i^2 x_i^2 )
 * Output class 1 if logit > 0 else 0. Weights: magic 0x464D3100, d, k, C; float32 w0, w[d], V[d][k]. */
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
    if (nw < 16 || hd[0] != 0x464D3100) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || K < 1 || d < 1) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16 + 4L * (1 + d + (long)d * K);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *w = p + 1;
    const float *V = p + 1 + d;  // [d][K]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *zV = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float linear = w0;
        for (int u = 0; u < K; u++) zV[u] = 0.0f;

        for (int j = 0; j < d; j++) {
            float xj = xi[j];
            linear += w[j] * xj;
            const float *vj = V + (long)j * K;
            for (int u = 0; u < K; u++) zV[u] += vj[u] * xj;
        }

        float inter = 0.0f;
        for (int u = 0; u < K; u++) {
            float sum_vx2 = 0.0f;
            for (int j = 0; j < d; j++) {
                float vju = V[(long)j * K + u];
                sum_vx2 += vju * vju * xi[j] * xi[j];
            }
            inter += zV[u] * zV[u] - sum_vx2;
        }
        inter *= 0.5f;
        float logit = linear + inter;

        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```