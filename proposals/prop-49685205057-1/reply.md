```hypothesis
Family: label-tinyformer (1-layer causal transformer with per-position token embeddings, D=64, FFN=256).
Why: Character-level LM with 16-byte context benefits from modeling all pairwise interactions via self-attention; Kneser-Ney captures only local n-gram stats. A tiny transformer fits in <2 MB weights and runs in ~20k Ir/item.
Failure: dev accuracy ≤ 0.5157 (label-kn) or Ir/item > 15000.
```
```python
"""label-tinyformer: 1-layer causal transformer for 16-byte context, 65-class next-char.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Weights format (little-endian):
  magic=0x54494E59, version=1, d=16, D=64, C=65, H=256
  token_emb[d,256,D], W_q[D,D], W_k[D,D], W_v[D,D], W_o[D,D],
  ln1_g[D], ln1_b[D], W1[D,H], b1[H], W2[H,D], b2[D],
  ln2_g[D], ln2_b[D], W_out[D,C], b_out[C]  (all float32)"""
import json, math, struct, sys
import numpy as np

SEED = 1
LR, BATCH, EPOCHS = 3e-4, 64, 15
D, H, C = 64, 256, 65
d = 16

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def xavier(fan_in, fan_out, rng):
    return (rng.uniform(-1, 1, (fan_in, fan_out)) * math.sqrt(6.0 / (fan_in + fan_out))).astype(np.float32)

def init_params(rng):
    p = {}
    p['tok'] = (rng.normal(0, 1/math.sqrt(D), (d, 256, D))).astype(np.float32)
    p['Wq'] = xavier(D, D, rng); p['Wk'] = xavier(D, D, rng); p['Wv'] = xavier(D, D, rng); p['Wo'] = xavier(D, D, rng)
    p['ln1_g'] = np.ones(D, np.float32); p['ln1_b'] = np.zeros(D, np.float32)
    p['W1'] = xavier(D, H, rng); p['b1'] = np.zeros(H, np.float32)
    p['W2'] = xavier(H, D, rng); p['b2'] = np.zeros(D, np.float32)
    p['ln2_g'] = np.ones(D, np.float32); p['ln2_b'] = np.zeros(D, np.float32)
    p['Wout'] = xavier(D, C, rng); p['bout'] = np.zeros(C, np.float32)
    return p

def layernorm(x, g, b, eps=1e-5):
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mu) * g / np.sqrt(var + eps) + b

def layernorm_back(dy, x, g, b, eps=1e-5):
    N = x.shape[-1]
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    ivar = 1.0 / np.sqrt(var + eps)
    x_hat = (x - mu) * ivar
    dg = (dy * x_hat).sum(axis=tuple(range(dy.ndim-1)))
    db = dy.sum(axis=tuple(range(dy.ndim-1)))
    dx_hat = dy * g
    dvar = (dx_hat * (x - mu) * -0.5 * ivar**3).sum(axis=-1, keepdims=True)
    dmu = (dx_hat * -ivar).sum(axis=-1, keepdims=True) + dvar * (-2.0 * (x - mu).mean(axis=-1, keepdims=True))
    dx = dx_hat * ivar + dvar * 2.0 * (x - mu) / N + dmu / N
    return dx, dg, db

def softmax(x):
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)

def causal_attn(q, k, v):  # q,k,v: (B, d, D)
    B = q.shape[0]
    scale = 1.0 / math.sqrt(D)
    scores = np.einsum('bid,bjd->bij', q, k) * scale
    mask = np.triu(np.ones((d, d), bool), 1)
    scores[:, mask] = -1e9
    attn = softmax(scores)
    out = np.einsum('bij,bjd->bid', attn, v)
    return out, attn, scores

def causal_attn_back(dout, q, k, v, attn, scores):
    B = q.shape[0]
    # dout: (B, d, D)
    dv = np.einsum('bij,bid->bjd', attn, dout)
    dattn = np.einsum('bid,bjd->bij', dout, v)
    # softmax backward
    dscores = attn * (dattn - (attn * dattn).sum(axis=-1, keepdims=True))
    dscores *= 1.0 / math.sqrt(D)
    dq = np.einsum('bij,bjd->bid', dscores, k)
    dk = np.einsum('bij,bid->bjd', dscores, q)
    return dq, dk, dv

def forward(X, p, train=True):
    B = X.shape[0]
    # embedding lookup
    emb = p['tok'][np.arange(d), X.T].transpose(1,0,2)  # (B, d, D)
    # attention
    q = emb @ p['Wq']; k = emb @ p['Wk']; v = emb @ p['Wv']
    attn_out, attn, scores = causal_attn(q, k, v)
    attn_out = attn_out @ p['Wo']
    # residual + ln1
    x = emb + attn_out
    ln1 = layernorm(x, p['ln1_g'], p['ln1_b'])
    # ffn
    h = np.maximum(0, ln1 @ p['W1'] + p['b1'])
    ffn_out = h @ p['W2'] + p['b2']
    # residual + ln2
    x2 = ln1 + ffn_out
    ln2 = layernorm(x2, p['ln2_g'], p['ln2_b'])
    # last position
    last = ln2[:, -1, :]
    logits = last @ p['Wout'] + p['bout']
    cache = (emb, q, k, v, attn, scores, attn_out, x, ln1, h, ffn_out, x2, ln2, last) if train else None
    return logits, cache

def backward(dlogits, cache, p, X):
    B = X.shape[0]
    emb, q, k, v, attn, scores, attn_out, x, ln1, h, ffn_out, x2, ln2, last = cache
    # output layer
    dWout = last.T @ dlogits
    dbout = dlogits.sum(axis=0)
    dlast = dlogits @ p['Wout'].T
    # ln2
    dln2 = np.zeros_like(ln2); dln2[:, -1, :] = dlast
    dx2, dln2_g, dln2_b = layernorm_back(dln2, x2, p['ln2_g'], p['ln2_b'])
    # residual 2
    dln1_2 = dx2
    dffn_out = dx2
    # ffn
    dh = dffn_out @ p['W2'].T
    dW2 = h.T @ dffn_out
    db2 = dffn_out.sum(axis=(0,1))
    # relu
    dh[h <= 0] = 0
    dln1_1 = dh @ p['W1'].T
    dW1 = ln1.reshape(-1, D).T @ dh.reshape(-1, H)
    db1 = dh.sum(axis=(0,1))
    # ln1
    dln1 = dln1_1 + dln1_2
    dx, dln1_g, dln1_b = layernorm_back(dln1, x, p['ln1_g'], p['ln1_b'])
    # residual 1
    demb = dx
    dattn_out = dx
    # attention output projection
    dWo = attn_out.reshape(-1, D).T @ dattn_out.reshape(-1, D)
    dattn_out = dattn_out @ p['Wo'].T
    # causal attention
    dq, dk, dv = causal_attn_back(dattn_out, q, k, v, attn, scores)
    # q,k,v projections
    dWq = emb.reshape(-1, D).T @ dq.reshape(-1, D)
    dWk = emb.reshape(-1, D).T @ dk.reshape(-1, D)
    dWv = emb.reshape(-1, D).T @ dv.reshape(-1, D)
    demb += dq @ p['Wq'].T + dk @ p['Wk'].T + dv @ p['Wv'].T
    # embedding gradient (scatter)
    dtok = np.zeros_like(p['tok'])
    for i in range(d):
        np.add.at(dtok[i], X[:, i], demb[:, i, :])
    grads = {
        'tok': dtok, 'Wq': dWq, 'Wk': dWk, 'Wv': dWv, 'Wo': dWo,
        'ln1_g': dln1_g, 'ln1_b': dln1_b,
        'W1': dW1, 'b1': db1, 'W2': dW2, 'b2': db2,
        'ln2_g': dln2_g, 'ln2_b': dln2_b,
        'Wout': dWout, 'bout': dbout
    }
    return grads

def loss_and_acc(logits, y):
    probs = softmax(logits)
    loss = -np.log(probs[np.arange(len(y)), y] + 1e-12).mean()
    acc = (probs.argmax(axis=1) == y).mean()
    return loss, acc, probs

def main():
    card = json.load(open(sys.argv[1]))
    assert card['input']['bytes'] == d and card['classes'] == C
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)
    p = init_params(rng)
    # Adam state
    m = {k: np.zeros_like(v) for k, v in p.items()}
    v = {k: np.zeros_like(v) for k, v in p.items()}
    t = 0
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            logits, cache = forward(xb, p)
            loss, acc, probs = loss_and_acc(logits, yb)
            dlogits = probs
            dlogits[np.arange(len(yb)), yb] -= 1.0
            dlogits /= len(yb)
            grads = backward(dlogits, cache, p, xb)
            t += 1
            for k in p:
                m[k] = 0.9 * m[k] + 0.1 * grads[k]
                v[k] = 0.999 * v[k] + 0.001 * grads[k] * grads[k]
                m_hat = m[k] / (1 - 0.9**t)
                v_hat = v[k] / (1 - 0.999**t)
                p[k] -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    # pack weights
    order = ['tok','Wq','Wk','Wv','Wo','ln1_g','ln1_b','W1','b1','W2','b2','ln2_g','ln2_b','Wout','bout']
    flat = b''.join(p[k].astype('<f4').tobytes() for k in order)
    hdr = struct.pack('<6i', 0x54494E59, 1, d, D, C, H)
    open(sys.argv[4], 'wb').write(hdr + flat)

if __name__ == '__main__':
    main()
```
```c
/* label-tinyformer infer.c: 1-layer causal transformer for 16-byte context.
 * ./infer weights.bin in.rec N  -> writes N records (1 byte each) to stdout. */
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

#define D 64
#define H 256
#define C 65
#define d 16

static void layernorm(const float *x, const float *g, const float *b, float *out) {
    float mu=0, var=0;
    for (int i=0;i<D;i++) mu += x[i];
    mu /= D;
    for (int i=0;i<D;i++) { float d=x[i]-mu; var += d*d; }
    var /= D;
    float ivar = 1.0f / sqrtf(var + 1e-5f);
    for (int i=0;i<D;i++) out[i] = (x[i]-mu)*ivar*g[i] + b[i];
}

static void softmax_inplace(float *x, int n) {
    float maxv = x[0];
    for (int i=1;i<n;i++) if (x[i]>maxv) maxv=x[i];
    float sum=0;
    for (int i=0;i<n;i++) { x[i]=expf(x[i]-maxv); sum+=x[i]; }
    for (int i=0;i<n;i++) x[i]/=sum;
}

static void matvec(const float *W, const float *x, float *y, int rows, int cols) {
    for (int i=0;i<rows;i++) {
        float s=0;
        for (int j=0;j<cols;j++) s += W[i*cols+j] * x[j];
        y[i]=s;
    }
}

static void matvec_add(const float *W, const float *x, float *y, int rows, int cols) {
    for (int i=0;i<rows;i++) {
        float s=0;
        for (int j=0;j<cols;j++) s += W[i*cols+j] * x[j];
        y[i] += s;
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx=0, N = atol(argv[3]), pos=0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t*)wb;
    if (nw < 24 || hd[0] != 0x54494E59 || hd[1] != 1 || hd[2] != d || hd[3] != D || hd[4] != C || hd[5] != H) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    size_t expect = 24
        + d*256*D*4 + 4*D*D*4 + D*4*2 + D*H*4 + H*4 + H*D*4 + D*4 + D*4*2 + D*C*4 + C*4;
    if (nw != (long)expect) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expect); return 3; }
    const float *p = (const float*)(wb + 24);
    const float *tok = p; p += d*256*D;
    const float *Wq = p; p += D*D;
    const float *Wk = p; p += D*D;
    const float *Wv = p; p += D*D;
    const float *Wo = p; p += D*D;
    const float *ln1_g = p; p += D;
    const float *ln1_b = p; p += D;
    const float *W1 = p; p += D*H;
    const float *b1 = p; p += H;
    const float *W2 = p; p += H*D;
    const float *b2 = p; p += D;
    const float *ln2_g = p; p += D;
    const float *ln2_b = p; p += D;
    const float *Wout = p; p += D*C;
    const float *bout = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float emb[d][D], q[d][D], k[d][D], v[d][D], attn_out[d][D], x_res[d][D], ln1[d][D], h_ffn[H], ffn_out[D], x2[d][D], ln2[d][D];
    float scores[d][d], attn_w[d][d], last[D], logits[C];

    for (long i=0;i<N;i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        /* embedding lookup */
        for (int t=0;t<d;t++) {
            const float *e = tok + (t*256 + xi[t])*D;
            for (int j=0;j<D;j++) emb[t][j] = e[j];
        }
        /* Q,K,V projections */
        for (int t=0;t<d;t++) {
            matvec(Wq, emb[t], q[t], D, D);
            matvec(Wk, emb[t], k[t], D, D);
            matvec(Wv, emb[t], v[t], D, D);
        }
        /* causal attention */
        float scale = 1.0f / sqrtf(D);
        for (int ti=0; ti<d; ti++) {
            for (int tj=0; tj<=ti; tj++) {
                float s=0;
                for (int j=0;j<D;j++) s += q[ti][j] * k[tj][j];
                scores[ti][tj] = s * scale;
            }
            for (int tj=ti+1; tj<d; tj++) scores[ti][tj] = -1e9f;
            /* softmax */
            float maxv = scores[ti][0];
            for (int tj=1;tj<d;tj++) if (scores[ti][tj]>maxv) maxv=scores[ti][tj];
            float sum=0;
            for (int tj=0;tj<d;tj++) { attn_w[ti][tj]=expf(scores[ti][tj]-maxv); sum+=attn_w[ti][tj]; }
            for (int tj=0;tj<d;tj++) attn_w[ti][tj]/=sum;
            /* weighted sum of v */
            for (int j=0;j<D;j++) {
                float s=0;
                for (int tj=0;tj<=ti;tj++) s += attn_w[ti][tj] * v[tj][j];
                attn_out[ti][j] = s;
            }
        }
        /* Wo projection + residual + ln1 */
        for (int t=0;t<d;t++) {
            matvec(Wo, attn_out[t], attn_out[t], D, D);  // reuse attn_out as temp
            for (int j=0;j<D;j++) x_res[t][j] = emb[t][j] + attn_out[t][j];
            layernorm(x_res[t], ln1_g, ln1_b, ln1[t]);
        }
        /* FFN: ReLU(ln1 @ W1 + b1) @ W2 + b2 */
        for (int t=0;t<d;t++) {
            matvec(W1, ln1[t], h_ffn, H, D);
            for (int j=0;j<H;j++) { h_ffn[j] += b1[j]; if (h_ffn[j]<0) h_ffn[j]=0; }
            matvec(W2, h_ffn, ffn_out, D, H);
            for (int j=0;j<D;j++) ffn_out[j] += b2[j];
            for (int j=0;j<D;j++) x2[t][j] = ln1[t][j] + ffn_out[j];
            layernorm(x2[t], ln2_g, ln2_b, ln2[t]);
        }
        /* last position -> output */
        for (int j=0;j<D;j++) last[j] = ln2[d-1][j];
        matvec(Wout, last, logits, C, D);
        for (int j=0;j<C;j++) logits[j] += bout[j];
        softmax_inplace(logits, C);
        unsigned char best = 0;
        for (int j=1;j<C;j++) if (logits[j] > logits[best]) best = j;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```