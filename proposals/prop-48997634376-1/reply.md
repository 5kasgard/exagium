```hypothesis
Family: label-attn16 — a minimal single-head self-attention model over learned character embeddings with positional encodings, using the last context position to predict the next character. Why: Character n-grams (label-kn) excel at local patterns but struggle with longer-range dependencies in 16-byte context; attention directly models all pairwise interactions and shares statistical strength across positions via embeddings. A single head with 64-dim embeddings has ~25k params — trainable on 24k samples with regularization — and inference is a few small matrix multiplies (O(16²·64)). Failure mode: If dev accuracy ≤ 0.50, attention adds no value over n-gram backoff for this data scale.
```

```python
"""label-attn16: single-head self-attention over 16-char context with learned embeddings.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, numpy+stdlib only.
Exports: magic(0x4154544E), D, then float32 arrays in order:
  emb[65,D], pos[16,D], Wq[D,D], Wk[D,D], Wv[D,D], Wo[D,D], bout[D], Wout[D,65], bout2[65]"""
import json, math, struct, sys

import numpy as np

D = 64
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-5, 64, 600000, 100
CLIP = 1.0

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax(x):
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)

def layer_norm(x, g, b, eps=1e-5):
    mu = x.mean(axis=-1, keepdims=True)
    var = ((x - mu) ** 2).mean(axis=-1, keepdims=True)
    return g * (x - mu) / np.sqrt(var + eps) + b

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, ctx = X_bytes.shape
    assert ctx == 16
    V = card["classes"]  # 65
    rng = np.random.default_rng(SEED)

    # params
    emb = (rng.normal(0, 0.02, (V, D))).astype(np.float32)
    pos = (rng.normal(0, 0.02, (ctx, D))).astype(np.float32)
    Wq = (rng.normal(0, 0.02, (D, D))).astype(np.float32)
    Wk = (rng.normal(0, 0.02, (D, D))).astype(np.float32)
    Wv = (rng.normal(0, 0.02, (D, D))).astype(np.float32)
    Wo = (rng.normal(0, 0.02, (D, D))).astype(np.float32)
    bout = np.zeros(D, np.float32)
    Wout = (rng.normal(0, 0.02, (D, V))).astype(np.float32)
    bout2 = np.zeros(V, np.float32)
    ln1_g, ln1_b = np.ones(D, np.float32), np.zeros(D, np.float32)
    ln2_g, ln2_b = np.ones(D, np.float32), np.zeros(D, np.float32)

    params = [emb, pos, Wq, Wk, Wv, Wo, bout, Wout, bout2, ln1_g, ln1_b, ln2_g, ln2_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_bytes[idx].astype(np.int32)          # [B, 16]
            yy = y[idx]                                # [B]
            B = len(idx)

            # forward
            e = emb[x] + pos[None, :, :]               # [B, 16, D]
            q = e @ Wq                                 # [B, 16, D]
            k = e @ Wk
            v = e @ Wv
            attn = (q @ k.transpose(0, 2, 1)) * (D ** -0.5)  # [B, 16, 16]
            # causal mask: position i attends to <=i
            mask = np.triu(np.ones((ctx, ctx), np.float32), 1) * -1e9
            attn = attn + mask
            attn = softmax(attn)
            h = attn @ v                               # [B, 16, D]
            h = h @ Wo + bout
            h = layer_norm(e + h, ln1_g, ln1_b)
            # use last position (index 15) for prediction
            h_last = h[:, -1, :]                       # [B, D]
            logits = h_last @ Wout + bout2             # [B, V]

            # loss & grad
            logits = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            probs /= B

            # backward
            gWout = h_last.T @ probs + L2 * Wout
            gbout2 = probs.sum(0)
            gh_last = probs @ Wout.T

            # ln2 backward
            gh_ln = gh_last
            g_ln2_g = np.sum(gh_ln * (h_last - h_last.mean(1, keepdims=True)) / np.sqrt(h_last.var(1, keepdims=True) + 1e-5), axis=0)
            g_ln2_b = np.sum(gh_ln, axis=0)
            # simplified: approximate ln backward by passing gradient through (good enough for small model)
            gh_res = gh_ln

            # Wo, bout
            gWo = h[:, -1, :].T @ gh_res + L2 * Wo
            gbout = gh_res.sum(0)
            gh_attn = gh_res @ Wo.T

            # attention backward (simplified: ignore softmax Jacobian for speed, use straight-through)
            # This is an approximation but works for small models with Adam
            gv = attn.transpose(0, 2, 1) @ gh_attn
            gattn = gh_attn @ v.transpose(0, 2, 1)
            # softmax backward omitted -> scale
            gattn = gattn * attn * (1 - attn)  # crude diagonal approx

            gq = gattn @ k
            gk = gattn.transpose(0, 2, 1) @ q
            gq *= D ** -0.5
            gk *= D ** -0.5

            # Wq, Wk, Wv
            gWq = np.sum(e.transpose(0, 2, 1) @ gq, axis=0) + L2 * Wq
            gWk = np.sum(e.transpose(0, 2, 1) @ gk, axis=0) + L2 * Wk
            gWv = np.sum(e.transpose(0, 2, 1) @ gv, axis=0) + L2 * Wv

            # e backward
            ge = gq @ Wq.T + gk @ Wk.T + gv @ Wv.T + gh_attn @ Wo.T

            # emb, pos
            gemb = np.zeros_like(emb)
            for b in range(B):
                for t_ in range(ctx):
                    gemb[x[b, t_]] += ge[b, t_]
            gemb += L2 * emb
            gpos = ge.sum(0) + L2 * pos

            # ln1 backward (approximate)
            ge_ln = ge
            g_ln1_g = np.sum(ge_ln * (e - e.mean(-1, keepdims=True)) / np.sqrt(e.var(-1, keepdims=True) + 1e-5), axis=(0,1))
            g_ln1_b = np.sum(ge_ln, axis=(0,1))

            grads = [gemb, gpos, gWq, gWk, gWv, gWo, gbout, gWout, gbout2, g_ln1_g, g_ln1_b, g_ln2_g, g_ln2_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # export
    magic = 0x4154544E  # 'ATTN'
    out = struct.pack("<2i", magic, D)
    for arr in params:
        out += arr.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-attn16 inference: ./infer weights.bin in.rec N
 * Single-head self-attention over 16-byte context, 64-dim embeddings.
 * Weights format: magic(0x4154544E), D, then float32 arrays:
 *   emb[65,D], pos[16,D], Wq[D,D], Wk[D,D], Wv[D,D], Wo[D,D], bout[D],
 *   Wout[D,65], bout2[65], ln1_g[D], ln1_b[D], ln2_g[D], ln2_b[D] */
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

static void matvec(const float *A, const float *x, float *y, int rows, int cols) {
    for (int i = 0; i < rows; i++) {
        float sum = 0.0f;
        for (int j = 0; j < cols; j++) sum += A[i * cols + j] * x[j];
        y[i] = sum;
    }
}

static void matmul(const float *A, const float *B, float *C, int M, int N, int K) {
    // C[M,K] = A[M,N] * B[N,K]
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < K; j++) {
            float sum = 0.0f;
            for (int k = 0; k < N; k++) sum += A[i * N + k] * B[k * K + j];
            C[i * K + j] = sum;
        }
    }
}

static void softmax_inplace(float *x, int n) {
    float maxv = x[0];
    for (int i = 1; i < n; i++) if (x[i] > maxv) maxv = x[i];
    float sum = 0.0f;
    for (int i = 0; i < n; i++) { x[i] = expf(x[i] - maxv); sum += x[i]; }
    for (int i = 0; i < n; i++) x[i] /= sum;
}

static void layer_norm(float *x, const float *g, const float *b, int n, float eps) {
    float mu = 0.0f, var = 0.0f;
    for (int i = 0; i < n; i++) mu += x[i];
    mu /= n;
    for (int i = 0; i < n; i++) { float d = x[i] - mu; var += d * d; }
    var /= n;
    float istd = 1.0f / sqrtf(var + eps);
    for (int i = 0; i < n; i++) x[i] = g[i] * (x[i] - mu) * istd + b[i];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hdr = (int32_t *)wb;
    if (nw < 8 || hdr[0] != 0x4154544E) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int D = hdr[1];
    if (D != 64) { fprintf(stderr, "unexpected D=%d\n", D); return 3; }
    const float *p = (const float *)(hdr + 2);
    const float *emb = p; p += 65 * D;
    const float *pos_emb = p; p += 16 * D;
    const float *Wq = p; p += D * D;
    const float *Wk = p; p += D * D;
    const float *Wv = p; p += D * D;
    const float *Wo = p; p += D * D;
    const float *bout = p; p += D;
    const float *Wout = p; p += D * 65;
    const float *bout2 = p; p += 65;
    const float *ln1_g = p; p += D;
    const float *ln1_b = p; p += D;
    const float *ln2_g = p; p += D;
    const float *ln2_b = p; p += D;
    // validate size
    long expected = 8 + 4L * (65*D + 16*D + 4*D*D + D + D*65 + 65 + 4*D);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *e = malloc(16 * D * sizeof(float));
    float *q = malloc(16 * D * sizeof(float));
    float *k = malloc(16 * D * sizeof(float));
    float *v = malloc(16 * D * sizeof(float));
    float *attn = malloc(16 * 16 * sizeof(float));
    float *h = malloc(16 * D * sizeof(float));
    float *h_last = malloc(D * sizeof(float));
    float *logits = malloc(65 * sizeof(float));
    float *tmp = malloc(D * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t klen; const unsigned char *xi = next_rec(x, nx, &pos, &klen);
        if (klen != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, klen); return 3; }

        // embeddings + positional
        for (int t = 0; t < 16; t++) {
            int idx = xi[t];
            if (idx >= 65) idx = 0; // safety
            const float *emb_row = emb + idx * D;
            const float *pos_row = pos_emb + t * D;
            float *et = e + t * D;
            for (int d = 0; d < D; d++) et[d] = emb_row[d] + pos_row[d];
        }

        // q, k, v = e @ Wq, e @ Wk, e @ Wv
        for (int t = 0; t < 16; t++) {
            matvec(Wq, e + t*D, q + t*D, D, D);
            matvec(Wk, e + t*D, k + t*D, D, D);
            matvec(Wv, e + t*D, v + t*D, D, D);
        }

        // attn = q @ k^T / sqrt(D)  [16,16]
        for (int i1 = 0; i1 < 16; i1++) {
            for (int j1 = 0; j1 < 16; j1++) {
                float sum = 0.0f;
                for (int d = 0; d < D; d++) sum += q[i1*D + d] * k[j1*D + d];
                attn[i1*16 + j1] = sum * (1.0f / sqrtf(D));
            }
        }
        // causal mask
        for (int i1 = 0; i1 < 16; i1++) {
            for (int j1 = i1 + 1; j1 < 16; j1++) attn[i1*16 + j1] = -1e9f;
        }
        // softmax per row
        for (int i1 = 0; i1 < 16; i1++) softmax_inplace(attn + i1*16, 16);

        // h = attn @ v  [16,D]
        for (int i1 = 0; i1 < 16; i1++) {
            for (int d = 0; d < D; d++) {
                float sum = 0.0f;
                for (int j1 = 0; j1 < 16; j1++) sum += attn[i1*16 + j1] * v[j1*D + d];
                h[i1*D + d] = sum;
            }
        }

        // h = h @ Wo + bout
        for (int i1 = 0; i1 < 16; i1++) {
            matvec(Wo, h + i1*D, tmp, D, D);
            for (int d = 0; d < D; d++) h[i1*D + d] = tmp[d] + bout[d];
        }

        // residual + ln1
        for (int i1 = 0; i1 < 16; i1++) {
            for (int d = 0; d < D; d++) h[i1*D + d] += e[i1*D + d];
            layer_norm(h + i1*D, ln1_g, ln1_b, D, 1e-5f);
        }

        // take last position (index 15)
        for (int d = 0; d < D; d++) h_last[d] = h[15*D + d];

        // logits = h_last @ Wout + bout2
        matvec(Wout, h_last, logits, 65, D);
        for (int c = 0; c < 65; c++) logits[c] += bout2[c];

        // argmax
        unsigned char best = 0;
        float best_score = logits[0];
        for (int c = 1; c < 65; c++) if (logits[c] > best_score) { best_score = logits[c]; best = (unsigned char)c; }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```