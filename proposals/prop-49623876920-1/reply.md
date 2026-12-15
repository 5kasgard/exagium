```hypothesis
We propose label-attnpool, an attention-pooling model over the 16-byte context. It learns token and positional embeddings (dimension D=32), projects them to keys and values, and uses a learned query vector to compute attention weights. The context vector is a weighted sum of values, then projected to 65 classes. This captures pairwise interactions between context positions and models longer-range dependencies better than n-grams or linear models. With ~13k parameters it trains quickly; inference is O(T·D²) and fast. If dev accuracy does not exceed 0.5157 (label-kn), the hypothesis fails.
```

```python
"""label-attnpool: attention pooling over 16-byte context.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Weights format: int32 magic=0x4154544E, D, T, C, vocab; float32 arrays in order:
token_emb[vocab*D], pos_emb[T*D], W_k[D*D], W_v[D*D], q[D], W_out[D*C], b_out[C]."""
import json, math, struct, sys

import numpy as np

D = 32
T = 16
VOCAB = 256
SEED = 1
LR = 1e-3
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8
MAGIC = 0x4154544E  # 'ATTN'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def softmax(x, axis=-1):
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x, dtype=np.float32)
    return e / np.sum(e, axis=axis, keepdims=True)

def cross_entropy_grad(logits, y):
    # logits: (B,C), y: (B,) int
    B = logits.shape[0]
    probs = softmax(logits, axis=1)
    probs[np.arange(B), y] -= 1.0
    return probs / B  # (B,C)

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == T
    assert card["classes"] == 65
    C = card["classes"]

    X_recs = records(sys.argv[2])
    y_recs = records(sys.argv[3])
    X = np.frombuffer(b"".join(X_recs), dtype=np.uint8).reshape(-1, T)
    y = np.array([r[0] for r in y_recs], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # init params
    scale = lambda fan_in: math.sqrt(6.0 / fan_in) if fan_in else 0.0
    token_emb = (rng.uniform(-1, 1, (VOCAB, D)) * scale(VOCAB)).astype(np.float32)
    pos_emb = (rng.uniform(-1, 1, (T, D)) * scale(T)).astype(np.float32)
    W_k = (rng.uniform(-1, 1, (D, D)) * scale(D)).astype(np.float32)
    W_v = (rng.uniform(-1, 1, (D, D)) * scale(D)).astype(np.float32)
    q = (rng.uniform(-1, 1, D) * scale(D)).astype(np.float32)
    W_out = (rng.uniform(-1, 1, (D, C)) * scale(D)).astype(np.float32)
    b_out = np.zeros(C, np.float32)

    params = [token_emb, pos_emb, W_k, W_v, q, W_out, b_out]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    sqrtD = math.sqrt(D)
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = X[idx]  # (B,T)
            yy = y[idx]  # (B,)
            B = x.shape[0]

            # forward
            emb = token_emb[x] + pos_emb  # (B,T,D)
            k = emb @ W_k  # (B,T,D)
            v_emb = emb @ W_v  # (B,T,D)
            scores = (k @ q) / sqrtD  # (B,T)
            attn = softmax(scores, axis=1)  # (B,T)
            context = (attn[:, :, None] * v_emb).sum(axis=1)  # (B,D)
            logits = context @ W_out + b_out  # (B,C)

            # loss gradient
            dlogits = cross_entropy_grad(logits, yy)  # (B,C)

            # backward
            dcontext = dlogits @ W_out.T  # (B,D)
            dW_out = context.T @ dlogits  # (D,C)
            db_out = dlogits.sum(axis=0)  # (C)

            # context = sum_t attn_t * v_t
            dv = dcontext[:, None, :] * attn[:, :, None]  # (B,T,D)
            dattn = (dcontext[:, None, :] * v_emb).sum(axis=2)  # (B,T)

            # attn = softmax(scores)
            dscores = attn * (dattn - (attn * dattn).sum(axis=1, keepdims=True))  # (B,T)

            # scores = (k @ q) / sqrtD
            dk = dscores[:, :, None] * q[None, None, :] / sqrtD  # (B,T,D)
            dq = (dk * k).sum(axis=(0,1)) / sqrtD  # (D,)

            # k = emb @ W_k, v = emb @ W_v
            dW_k = np.einsum('btd,bte->de', emb, dk)  # (D,D)
            dW_v = np.einsum('btd,bte->de', emb, dv)  # (D,D)

            demb_k = dk @ W_k.T  # (B,T,D)
            demb_v = dv @ W_v.T  # (B,T,D)
            demb = demb_k + demb_v  # (B,T,D)

            # emb = token_emb[x] + pos_emb
            dtoken_emb = np.zeros_like(token_emb)
            dpos_emb = np.zeros_like(pos_emb)
            np.add.at(dtoken_emb, x.ravel(), demb.reshape(-1, D))
            dpos_emb += demb.sum(axis=0)

            grads = [dtoken_emb, dpos_emb, dW_k, dW_v, dq, dW_out, db_out]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = BETA1 * m[i] + (1 - BETA1) * gr
                v[i] = BETA2 * v[i] + (1 - BETA2) * gr * gr
                m_hat = m[i] / (1 - BETA1 ** t)
                v_hat = v[i] / (1 - BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    # write weights
    out = struct.pack("<5i", MAGIC, D, T, C, VOCAB)
    for arr in params:
        out += arr.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-attnpool inference: ./infer weights.bin in.rec N
 * Each input record: 16 bytes. Output: one byte class index. */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hdr = (int32_t*)wb;
    if (nw < 20 || hdr[0] != 0x4154544E) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int D = hdr[1], T = hdr[2], C = hdr[3], VOCAB = hdr[4];
    if (D <= 0 || T != 16 || C != 65 || VOCAB != 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 20 +
        (size_t)VOCAB * D * 4 +
        (size_t)T * D * 4 +
        2 * (size_t)D * D * 4 +
        (size_t)D * 4 +
        (size_t)D * C * 4 +
        (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *p = (float*)(wb + 20);
    float *token_emb = p; p += VOCAB * D;
    float *pos_emb = p; p += T * D;
    float *W_k = p; p += D * D;
    float *W_v = p; p += D * D;
    float *q = p; p += D;
    float *W_out = p; p += D * C;
    float *b_out = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb = malloc(T * D * sizeof(float));
    float *k = malloc(T * D * sizeof(float));
    float *v = malloc(T * D * sizeof(float));
    float *scores = malloc(T * sizeof(float));
    float *attn = malloc(T * sizeof(float));
    float *context = malloc(D * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t klen; const unsigned char *xi = next_rec(x, nx, &pos, &klen);
        if (klen != (uint32_t)T) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, klen, T); return 3; }

        // emb = token_emb[xi[t]] + pos_emb[t]
        for (int t = 0; t < T; t++) {
            const float *te = token_emb + xi[t] * D;
            const float *pe = pos_emb + t * D;
            float *e = emb + t * D;
            for (int d = 0; d < D; d++) e[d] = te[d] + pe[d];
        }

        // k = emb @ W_k, v = emb @ W_v
        for (int t = 0; t < T; t++) {
            float *kt = k + t * D;
            float *vt = v + t * D;
            const float *et = emb + t * D;
            for (int d = 0; d < D; d++) {
                float sumk = 0.0f, sumv = 0.0f;
                for (int e = 0; e < D; e++) {
                    sumk += et[e] * W_k[e * D + d];
                    sumv += et[e] * W_v[e * D + d];
                }
                kt[d] = sumk;
                vt[d] = sumv;
            }
        }

        // scores[t] = dot(k[t], q) / sqrt(D)
        float sqrtD = sqrtf((float)D);
        for (int t = 0; t < T; t++) {
            float sum = 0.0f;
            const float *kt = k + t * D;
            for (int d = 0; d < D; d++) sum += kt[d] * q[d];
            scores[t] = sum / sqrtD;
        }

        // softmax
        float maxs = scores[0];
        for (int t = 1; t < T; t++) if (scores[t] > maxs) maxs = scores[t];
        float sumexp = 0.0f;
        for (int t = 0; t < T; t++) {
            attn[t] = expf(scores[t] - maxs);
            sumexp += attn[t];
        }
        for (int t = 0; t < T; t++) attn[t] /= sumexp;

        // context = sum_t attn[t] * v[t]
        for (int d = 0; d < D; d++) context[d] = 0.0f;
        for (int t = 0; t < T; t++) {
            float a = attn[t];
            const float *vt = v + t * D;
            for (int d = 0; d < D; d++) context[d] += a * vt[d];
        }

        // logits = context @ W_out + b_out
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int d = 0; d < D; d++) sum += context[d] * W_out[d * C + c];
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