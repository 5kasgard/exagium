```hypothesis
We propose a "TinyTransformer" family: a single-layer transformer with shared token/positional embeddings, multi-head attention (2 heads), and a feedforward block, trained with Adam. The 16-byte fixed context is ideal for self-attention to capture long-range character dependencies beyond n-grams. If dev accuracy does not exceed 0.52, the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters
D = 32          # embedding dimension
H = 2           # attention heads
HEAD_DIM = 16   # D = H * HEAD_DIM
FF_DIM = 128    # feedforward inner dim
SEED, LR, BATCH, EPOCHS, L2 = 1, 3e-4, 64, 30, 1e-5
EPS = 1e-8

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    rng = np.random.default_rng(SEED)

    # Parameters
    token_emb = rng.normal(0, 0.02, (256, D)).astype(np.float32)
    pos_emb   = rng.normal(0, 0.02, (d, D)).astype(np.float32)
    ln1_g, ln1_b = np.ones(D, np.float32), np.zeros(D, np.float32)
    Wq = rng.normal(0, 0.02, (D, D)).astype(np.float32); bq = np.zeros(D, np.float32)
    Wk = rng.normal(0, 0.02, (D, D)).astype(np.float32); bk = np.zeros(D, np.float32)
    Wv = rng.normal(0, 0.02, (D, D)).astype(np.float32); bv = np.zeros(D, np.float32)
    Wo = rng.normal(0, 0.02, (D, D)).astype(np.float32); bo = np.zeros(D, np.float32)
    ln2_g, ln2_b = np.ones(D, np.float32), np.zeros(D, np.float32)
    W1 = rng.normal(0, 0.02, (D, FF_DIM)).astype(np.float32); b1 = np.zeros(FF_DIM, np.float32)
    W2 = rng.normal(0, 0.02, (FF_DIM, D)).astype(np.float32); b2 = np.zeros(D, np.float32)
    ln3_g, ln3_b = np.ones(D, np.float32), np.zeros(D, np.float32)
    Wout = rng.normal(0, 0.02, (D, C)).astype(np.float32); bout = np.zeros(C, np.float32)

    params = [token_emb, pos_emb, ln1_g, ln1_b, Wq, bq, Wk, bk, Wv, bv, Wo, bo,
              ln2_g, ln2_b, W1, b1, W2, b2, ln3_g, ln3_b, Wout, bout]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward(batch_idx):
        x = X_bytes[batch_idx]          # (B, d)
        B = x.shape[0]
        # Embedding
        e = token_emb[x] + pos_emb[None]  # (B, d, D)
        # LayerNorm1
        mu = e.mean(axis=-1, keepdims=True)
        var = e.var(axis=-1, keepdims=True)
        e_hat = (e - mu) / np.sqrt(var + 1e-5)
        ln1_out = e_hat * ln1_g + ln1_b
        # Attention
        Q = ln1_out @ Wq + bq  # (B, d, D)
        K = ln1_out @ Wk + bk
        V = ln1_out @ Wv + bv
        # Split heads
        Q = Q.reshape(B, d, H, HEAD_DIM).transpose(0,2,1,3)  # (B, H, d, HEAD_DIM)
        K = K.reshape(B, d, H, HEAD_DIM).transpose(0,2,1,3)
        V = V.reshape(B, d, H, HEAD_DIM).transpose(0,2,1,3)
        # Scores
        scores = Q @ K.transpose(0,1,3,2) / math.sqrt(HEAD_DIM)  # (B, H, d, d)
        # Causal mask? Not needed for fixed context; we use all positions.
        # Softmax
        scores_max = scores.max(axis=-1, keepdims=True)
        exp_scores = np.exp(scores - scores_max)
        attn = exp_scores / exp_scores.sum(axis=-1, keepdims=True)
        # Weighted sum
        out = attn @ V  # (B, H, d, HEAD_DIM)
        out = out.transpose(0,2,1,3).reshape(B, d, D)
        attn_out = out @ Wo + bo
        # Residual + LayerNorm2
        x2 = ln1_out + attn_out
        mu2 = x2.mean(axis=-1, keepdims=True)
        var2 = x2.var(axis=-1, keepdims=True)
        x2_hat = (x2 - mu2) / np.sqrt(var2 + 1e-5)
        ln2_out = x2_hat * ln2_g + ln2_b
        # FFN
        ffn = np.maximum(ln2_out @ W1 + b1, 0) @ W2 + b2
        # Residual + LayerNorm3
        x3 = ln2_out + ffn
        mu3 = x3.mean(axis=-1, keepdims=True)
        var3 = x3.var(axis=-1, keepdims=True)
        x3_hat = (x3 - mu3) / np.sqrt(var3 + 1e-5)
        ln3_out = x3_hat * ln3_g + ln3_b
        # Output (use last position)
        last = ln3_out[:, -1]  # (B, D)
        logits = last @ Wout + bout  # (B, C)
        return logits, (x, e, e_hat, mu, var, ln1_out, Q, K, V, scores, attn, out, attn_out,
                        x2, x2_hat, mu2, var2, ln2_out, ffn, x3, x3_hat, mu3, var3, ln3_out, last)

    def loss_and_grad(logits, y_batch):
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(B), y_batch] + 1e-12).mean()
        dlogits = probs.copy()
        dlogits[np.arange(B), y_batch] -= 1.0
        dlogits /= B
        return loss, dlogits

    def backward(dlogits, cache):
        (x, e, e_hat, mu, var, ln1_out, Q, K, V, scores, attn, out, attn_out,
         x2, x2_hat, mu2, var2, ln2_out, ffn, x3, x3_hat, mu3, var3, ln3_out, last) = cache
        B = x.shape[0]
        dWout = last.T @ dlogits
        dbout = dlogits.sum(axis=0)
        dlast = dlogits @ Wout.T
        # LayerNorm3 backward
        dln3_out = dlast
        dx3_hat = dln3_out * ln3_g
        dln3_g = (dln3_out * x3_hat).sum(axis=(0,1))
        dln3_b = dln3_out.sum(axis=(0,1))
        # x3 = ln2_out + ffn
        dln2_out = dx3_hat.copy()
        dffn = dx3_hat.copy()
        # FFN backward
        # ffn = relu(ln2_out @ W1 + b1) @ W2 + b2
        dW2 = (np.maximum(ln2_out @ W1 + b1, 0).reshape(-1, FF_DIM)).T @ dffn.reshape(-1, D)
        db2 = dffn.reshape(-1, D).sum(axis=0)
        drelu = dffn @ W2.T
        drelu[ln2_out @ W1 + b1 <= 0] = 0
        dW1 = ln2_out.reshape(-1, D).T @ drelu.reshape(-1, FF_DIM)
        db1 = drelu.reshape(-1, FF_DIM).sum(axis=0)
        dln2_out += drelu @ W1.T
        # LayerNorm2 backward
        dx2_hat = dln2_out * ln2_g
        dln2_g = (dln2_out * x2_hat).sum(axis=(0,1))
        dln2_b = dln2_out.sum(axis=(0,1))
        # x2 = ln1_out + attn_out
        dln1_out = dx2_hat.copy()
        dattn_out = dx2_hat.copy()
        # attn_out = out @ Wo + bo
        dWo = out.reshape(-1, D).T @ dattn_out.reshape(-1, D)
        dbo = dattn_out.reshape(-1, D).sum(axis=0)
        dout = dattn_out @ Wo.T
        # out = (attn @ V) reshaped
        # out = attn.transpose(0,2,1,3).reshape(B, d, D)
        dattn_trans = dout.reshape(B, d, H, HEAD_DIM).transpose(0,2,1,3)
        # dattn = dattn_trans @ V.transpose(0,1,3,2)
        dattn = dattn_trans @ V.transpose(0,1,3,2)
        dV = attn.transpose(0,1,3,2) @ dattn_trans
        # attn = softmax(scores)
        # Backprop through softmax
        dscores = attn * (dattn - (attn * dattn).sum(axis=-1, keepdims=True))
        dscores /= math.sqrt(HEAD_DIM)
        # scores = Q @ K.transpose / sqrt
        dQ = dscores @ K
        dK = dscores.transpose(0,1,3,2) @ Q
        # Q = ln1_out @ Wq + bq, etc.
        dWq = ln1_out.reshape(-1, D).T @ dQ.reshape(-1, D)
        dbq = dQ.reshape(-1, D).sum(axis=0)
        dln1_out_q = dQ @ Wq.T
        dWk = ln1_out.reshape(-1, D).T @ dK.reshape(-1, D)
        dbk = dK.reshape(-1, D).sum(axis=0)
        dln1_out_k = dK @ Wk.T
        dWv = ln1_out.reshape(-1, D).T @ dV.reshape(-1, D)
        dbv = dV.reshape(-1, D).sum(axis=0)
        dln1_out_v = dV @ Wv.T
        dln1_out += dln1_out_q + dln1_out_k + dln1_out_v
        # LayerNorm1 backward
        de_hat = dln1_out * ln1_g
        dln1_g = (dln1_out * e_hat).sum(axis=(0,1))
        dln1_b = dln1_out.sum(axis=(0,1))
        # e_hat = (e - mu) / sqrt(var+eps)
        # Standard layernorm backward
        N = D
        dx = (de_hat - de_hat.mean(axis=-1, keepdims=True) - e_hat * (de_hat * e_hat).mean(axis=-1, keepdims=True)) / np.sqrt(var + 1e-5)
        # e = token_emb[x] + pos_emb
        # token_emb gradient
        dtoken_emb = np.zeros_like(token_emb)
        for b in range(B):
            for i in range(d):
                dtoken_emb[x[b,i]] += dx[b,i]
        dpos_emb = dx.sum(axis=0)
        return [dtoken_emb, dpos_emb, dln1_g, dln1_b, dWq, dbq, dWk, dbk, dWv, dbv, dWo, dbo,
                dln2_g, dln2_b, dW1, db1, dW2, db2, dln3_g, dln3_b, dWout, dbout]

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            logits, cache = forward(idx)
            loss, dlogits = loss_and_grad(logits, y[idx])
            grads = backward(dlogits, cache)
            # L2 regularization
            for i, p in enumerate(params):
                grads[i] += L2 * p
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9**t)
                v_hat = v[i] / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    # Write weights
    magic = 0x54494E59  # 'TINY'
    header = struct.pack("<7i", magic, d, D, H, HEAD_DIM, FF_DIM, C)
    body = b"".join(p.astype("<f4").tobytes() for p in params)
    open(sys.argv[4], "wb").write(header + body)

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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

#define D 32
#define H 2
#define HDIM 16
#define FFDIM 128
#define C 65
#define CTX 16

static float token_emb[256][D];
static float pos_emb[CTX][D];
static float ln1_g[D], ln1_b[D];
static float Wq[D][D], bq[D];
static float Wk[D][D], bk[D];
static float Wv[D][D], bv[D];
static float Wo[D][D], bo[D];
static float ln2_g[D], ln2_b[D];
static float W1[D][FFDIM], b1[FFDIM];
static float W2[FFDIM][D], b2[D];
static float ln3_g[D], ln3_b[D];
static float Wout[D][C], bout[C];

static float e[CTX][D];
static float ln1_out[CTX][D];
static float Q[H][CTX][HDIM], K[H][CTX][HDIM], V[H][CTX][HDIM];
static float scores[H][CTX][CTX];
static float attn[H][CTX][CTX];
static float attn_out[CTX][D];
static float x2[CTX][D];
static float ln2_out[CTX][D];
static float ffn[CTX][D];
static float x3[CTX][D];
static float ln3_out[CTX][D];
static float last[D];
static float logits[C];

static void matvec(const float *A, const float *x, float *y, int rows, int cols) {
    for (int i=0;i<rows;i++) {
        float s=0; for(int j=0;j<cols;j++) s+=A[i*cols+j]*x[j];
        y[i]=s;
    }
}

static void matmat(const float *A, const float *B, float *C, int M, int N, int K) {
    for(int i=0;i<M;i++) for(int j=0;j<N;j++) {
        float s=0; for(int k=0;k<K;k++) s+=A[i*K+k]*B[k*N+j];
        C[i*N+j]=s;
    }
}

static void add_bias(float *x, const float *b, int n) { for(int i=0;i<n;i++) x[i]+=b[i]; }

static void layernorm(const float *x, const float *g, const float *b, float *y, int n) {
    float mu=0, var=0; for(int i=0;i<n;i++) mu+=x[i]; mu/=n;
    for(int i=0;i<n;i++) { float d=x[i]-mu; var+=d*d; } var/=n;
    for(int i=0;i<n;i++) y[i]=(x[i]-mu)/sqrtf(var+1e-5f)*g[i]+b[i];
}

static void softmax_rows(float *mat, int rows, int cols) {
    for(int i=0;i<rows;i++) {
        float maxv=mat[i*cols];
        for(int j=1;j<cols;j++) if(mat[i*cols+j]>maxv) maxv=mat[i*cols+j];
        float sum=0; for(int j=0;j<cols;j++) { mat[i*cols+j]=expf(mat[i*cols+j]-maxv); sum+=mat[i*cols+j]; }
        for(int j=0;j<cols;j++) mat[i*cols+j]/=sum;
    }
}

static void relu_inplace(float *x, int n) { for(int i=0;i<n;i++) if(x[i]<0) x[i]=0; }

int main(int argc, char **argv) {
    if (argc!=4) { fprintf(stderr,"usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx=0, N=atol(argv[3]), pos=0;
    float *w = (float*)slurp(argv[1], &nw);
    int32_t *hdr = (int32_t*)w;
    if (nw < 28 || hdr[0]!=0x54494E59) { fprintf(stderr,"bad weights\n"); return 3; }
    int d=hdr[1], Dm=hdr[2], Hm=hdr[3], HDIMm=hdr[4], FFDIMm=hdr[5], Cm=hdr[6];
    if (d!=CTX || Dm!=D || Hm!=H || HDIMm!=HDIM || FFDIMm!=FFDIM || Cm!=C) { fprintf(stderr,"bad dims\n"); return 3; }
    long expected = 28 + 4L*(256*D + CTX*D + D*6 + D*3 + D*D + D + D*2 + D*FFDIM + FFDIM + FFDIM*D + D + D*2 + D*C + C);
    if (nw != expected) { fprintf(stderr,"bad weights size %ld != %ld\n", nw, expected); return 3; }

    float *p = w + 7;
    memcpy(token_emb, p, 256*D*4); p+=256*D;
    memcpy(pos_emb, p, CTX*D*4); p+=CTX*D;
    memcpy(ln1_g, p, D*4); p+=D;
    memcpy(ln1_b, p, D*4); p+=D;
    memcpy(Wq, p, D*D*4); p+=D*D; memcpy(bq, p, D*4); p+=D;
    memcpy(Wk, p, D*D*4); p+=D*D; memcpy(bk, p, D*4); p+=D;
    memcpy(Wv, p, D*D*4); p+=D*D; memcpy(bv, p, D*4); p+=D;
    memcpy(Wo, p, D*D*4); p+=D*D; memcpy(bo, p, D*4); p+=D;
    memcpy(ln2_g, p, D*4); p+=D; memcpy(ln2_b, p, D*4); p+=D;
    memcpy(W1, p, D*FFDIM*4); p+=D*FFDIM; memcpy(b1, p, FFDIM*4); p+=FFDIM;
    memcpy(W2, p, FFDIM*D*4); p+=FFDIM*D; memcpy(b2, p, D*4); p+=D;
    memcpy(ln3_g, p, D*4); p+=D; memcpy(ln3_b, p, D*4); p+=D;
    memcpy(Wout, p, D*C*4); p+=D*C; memcpy(bout, p, C*4);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i=0; i<N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr,"item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding
        for(int t=0;t<d;t++) for(int j=0;j<D;j++) e[t][j]=token_emb[xi[t]][j]+pos_emb[t][j];
        // LayerNorm1
        for(int t=0;t<d;t++) layernorm(e[t], ln1_g, ln1_b, ln1_out[t], D);
        // Attention projections
        for(int t=0;t<d;t++) {
            matvec((float*)Wq, ln1_out[t], (float*)Q[0][t], D, D); // reuse Q as flat for matvec
            matvec((float*)Wk, ln1_out[t], (float*)K[0][t], D, D);
            matvec((float*)Wv, ln1_out[t], (float*)V[0][t], D, D);
        }
        add_bias((float*)Q[0], bq, d*D);
        add_bias((float*)K[0], bk, d*D);
        add_bias((float*)V[0], bv, d*D);
        // Split heads (already in Q,K,V as [H][d][HDIM] because D=H*HDIM)
        // Scores
        for(int h=0;h<H;h++) for(int i=0;i<d;i++) for(int j=0;j<d;j++) {
            float s=0; for(int k=0;k<HDIM;k++) s+=Q[h][i][k]*K[h][j][k];
            scores[h][i][j]=s/sqrtf(HDIM);
        }
        // Softmax
        for(int h=0;h<H;h++) softmax_rows((float*)scores[h], d, d);
        // attn = scores @ V
        for(int h=0;h<H;h++) for(int i=0;i<d;i++) for(int k=0;k<HDIM;k++) {
            float s=0; for(int j=0;j<d;j++) s+=scores[h][i][j]*V[h][j][k];
            attn[h][i][k]=s;
        }
        // Concatenate heads -> out [d][D]
        for(int i=0;i<d;i++) for(int h=0;h<H;h++) for(int k=0;k<HDIM;k++)
            attn_out[i][h*HDIM+k]=attn[h][i][k];
        // Output projection
        for(int i=0;i<d;i++) matvec((float*)Wo, attn_out[i], attn_out[i], D, D);
        add_bias((float*)attn_out, bo, d*D);
        // Residual + LayerNorm2
        for(int i=0;i<d;i++) for(int j=0;j<D;j++) x2[i][j]=ln1_out[i][j]+attn_out[i][j];
        for(int i=0;i<d;i++) layernorm(x2[i], ln2_g, ln2_b, ln2_out[i], D);
        // FFN
        for(int i=0;i<d;i++) {
            matvec((float*)W1, ln2_out[i], ffn[i], FFDIM, D);
            add_bias(ffn[i], b1, FFDIM);
            relu_inplace(ffn[i], FFDIM);
            matvec((float*)W2, ffn[i], ffn[i], D, FFDIM);
            add_bias(ffn[i], b2, D);
        }
        // Residual + LayerNorm3
        for(int i=0;i<d;i++) for(int j=0;j<D;j++) x3[i][j]=ln2_out[i][j]+ffn[i][j];
        for(int i=0;i<d;i++) layernorm(x3[i], ln3_g, ln3_b, ln3_out[i], D);
        // Output (last position)
        matvec((float*)Wout, ln3_out[d-1], logits, C, D);
        add_bias(logits, bout, C);
        // Argmax
        unsigned char best=0;
        for(int c=1;c<C;c++) if(logits[c]>logits[best]) best=c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```