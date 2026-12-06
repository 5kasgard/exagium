```hypothesis
Family: label-gru (tiny GRU with shared byte embeddings).
Why: Character-level language modeling benefits from sequential state; a 32-d embedding + 64-d GRU captures n-gram statistics and longer dependencies with ~31k parameters, far fewer than the Kneser-Ney tables. Fixed 16-step unrolling makes inference fast and deterministic.
Failure signal: If dev accuracy ≤ 0.5157 (Kneser-Ney) or inference cost exceeds label-linear by >10×, the architecture is not a good trade-off.
```

```python
"""label-gru: tiny GRU with shared byte embeddings for 16-byte context.
train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, numpy only.
Tunes lr & epochs on last 20% of train, then retrains on all data.
Weight format (little-endian):
  int32 magic=0x47525531, E, H, C, d
  float32[E*256] embedding
  float32[3*(E+H)*H] W_z, W_r, W_h (concatenated)
  float32[3*H] b_z, b_r, b_h
  float32[H*C] W_out, float32[C] b_out
"""
import json, math, struct, sys
import numpy as np

SEED = 1
EMB_DIM = 32
HIDDEN = 64
BATCH = 64
GRID_LR = [0.001, 0.003, 0.01]
GRID_EPOCHS = [10, 20, 30]
CLIP = 1.0

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def sigmoid(x): return 1/(1+np.exp(-x))
def dsigmoid(y): return y*(1-y)
def dtanh(y): return 1-y*y

def gru_forward(x, h0, params):
    """x: (T,B,E), h0: (B,H) -> h: (T,B,H), cache for backward"""
    E, H = params['E'], params['H']
    Wz, Wr, Wh = params['Wz'], params['Wr'], params['Wh']
    bz, br, bh = params['bz'], params['br'], params['bh']
    T, B = x.shape[0], x.shape[1]
    h = np.zeros((T, B, H), np.float32)
    z_gate = np.zeros((T, B, H), np.float32)
    r_gate = np.zeros((T, B, H), np.float32)
    h_tilde = np.zeros((T, B, H), np.float32)
    h_prev = h0
    for t in range(T):
        xh = np.concatenate([x[t], h_prev], axis=1)           # (B, E+H)
        z = sigmoid(xh @ Wz + bz)
        r = sigmoid(xh @ Wr + br)
        xrh = np.concatenate([x[t], r * h_prev], axis=1)
        ht = np.tanh(xrh @ Wh + bh)
        h_cur = (1 - z) * h_prev + z * ht
        h[t] = h_cur
        z_gate[t], r_gate[t], h_tilde[t] = z, r, ht
        h_prev = h_cur
    return h, (z_gate, r_gate, h_tilde, h0)

def gru_backward(dh_out, cache, x, params):
    """dh_out: (T,B,H) -> grads for params, dx: (T,B,E), dh0: (B,H)"""
    E, H = params['E'], params['H']
    z_gate, r_gate, h_tilde, h0 = cache
    T, B = x.shape[0], x.shape[1]
    dWz = np.zeros_like(params['Wz']); dWr = np.zeros_like(params['Wr']); dWh = np.zeros_like(params['Wh'])
    dbz = np.zeros_like(params['bz']); dbr = np.zeros_like(params['br']); dbh = np.zeros_like(params['bh'])
    dx = np.zeros_like(x)
    dh_next = np.zeros((B, H), np.float32)
    h_prev = h0
    for t in reversed(range(T)):
        dh = dh_out[t] + dh_next
        z, r, ht = z_gate[t], r_gate[t], h_tilde[t]
        h_cur = (1 - z) * h_prev + z * ht
        # gradients wrt z, r, ht
        dz = dh * (ht - h_prev)
        dr = dh * z * (h_prev * (1 - ht*ht))  # will be multiplied by xh later
        dht = dh * z
        # gate derivatives
        dz *= dsigmoid(z)
        dr *= dsigmoid(r)
        dht *= dtanh(ht)
        # xh = [x[t], h_prev]
        xh = np.concatenate([x[t], h_prev], axis=1)
        xrh = np.concatenate([x[t], r * h_prev], axis=1)
        # param grads
        dWz += xh.T @ dz
        dbz += dz.sum(0)
        dWr += xh.T @ dr
        dbr += dr.sum(0)
        dWh += xrh.T @ dht
        dbh += dht.sum(0)
        # dxh, dxrh
        dxh_z = dz @ Wz.T
        dxh_r = dr @ Wr.T
        dxh = dxh_z + dxh_r
        dxrh = dht @ Wh.T
        # split dxh into dx[t] and dh_prev
        dx[t] += dxh[:, :E]
        dh_prev = dxh[:, E:]
        # dxrh into dx[t] and d(r*h_prev)
        dx[t] += dxrh[:, :E]
        drh = dxrh[:, E:]
        # d(r*h_prev) = r * dh_prev + h_prev * dr
        dh_prev += r * drh
        dr_contrib = h_prev * drh
        # dr_contrib adds to dr (already accounted in dr above? careful: dr was used for xh, but dr_contrib is additional gradient to r gate)
        # Actually dr gate already got gradient from xh path; we need to add dr_contrib to dr before computing dxh_r? 
        # But we already computed dxh_r using original dr. So we must accumulate dr_total = dr + dr_contrib and redo?
        # Simpler: combine before splitting. Let's recompute dr_total.
        # We'll restructure: compute total dr = dr (from xh) + dr_contrib (from xrh)
        # But we already used dr to compute dxh_r and dWr, dbr. So we need to add dr_contrib to dr and then add its contributions.
        # Instead, we can compute gradients for r gate in two parts. Let's do it cleanly:
        # We'll compute dr_total = dr + dr_contrib, then add (dr_total - dr) @ Wr.T to dxh and (dr_total - dr).sum(0) to dbr, etc.
        # But we already added dr contributions to dWr, dbr, dxh_r. So we just add the extra.
        dr_extra = dr_contrib
        dWr += xh.T @ dr_extra
        dbr += dr_extra.sum(0)
        dxh += dr_extra @ Wr.T
        dx[t] += dxh[:, :E]
        dh_prev += dxh[:, E:]
        # also dh_prev gets contribution from (1-z)
        dh_prev += (1 - z) * dh
        dh_next = dh_prev
        h_prev = h[t-1] if t>0 else h0
    dh0 = dh_next
    return {'dWz':dWz, 'dWr':dWr, 'dWh':dWh, 'dbz':dbz, 'dbr':dbr, 'dbh':dbh}, dx, dh0

def softmax_cross_entropy(logits, y):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(len(y)), y] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(len(y)), y] -= 1
    grad /= len(y)
    return loss, grad.astype(np.float32)

def accuracy(logits, y):
    return (logits.argmax(1) == y).mean()

def train_eval(X_tr, y_tr, X_va, y_va, lr, epochs, rng):
    n, d = X_tr.shape
    C = 65
    E, H = EMB_DIM, HIDDEN
    # params
    emb = (rng.uniform(-1,1,(256,E)) * math.sqrt(3/E)).astype(np.float32)
    Wz = (rng.uniform(-1,1,(E+H,H)) * math.sqrt(6/(E+H))).astype(np.float32)
    Wr = (rng.uniform(-1,1,(E+H,H)) * math.sqrt(6/(E+H))).astype(np.float32)
    Wh = (rng.uniform(-1,1,(E+H,H)) * math.sqrt(6/(E+H))).astype(np.float32)
    bz = np.zeros(H, np.float32); br = np.zeros(H, np.float32); bh = np.zeros(H, np.float32)
    Wout = (rng.uniform(-1,1,(H,C)) * math.sqrt(6/H)).astype(np.float32)
    bout = np.zeros(C, np.float32)
    # Adam state
    params = {'emb':emb,'Wz':Wz,'Wr':Wr,'Wh':Wh,'bz':bz,'br':br,'bh':bh,'Wout':Wout,'bout':bout}
    m = {k:np.zeros_like(v) for k,v in params.items()}
    v = {k:np.zeros_like(v) for k,v in params.items()}
    t = 0
    best_acc, best_params = 0, None
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X_tr[idx]          # (B,16)
            yb = y_tr[idx]
            # embed
            x_emb = emb[xb]         # (B,16,E) -> transpose to (16,B,E)
            x_emb = x_emb.transpose(1,0,2)
            h0 = np.zeros((len(yb), H), np.float32)
            # forward
            h, cache = gru_forward(x_emb, h0, {'E':E,'H':H,'Wz':Wz,'Wr':Wr,'Wh':Wh,'bz':bz,'br':br,'bh':bh})
            logits = h[-1] @ Wout + bout
            loss, dlogits = softmax_cross_entropy(logits, yb)
            # backward output
            dWout = h[-1].T @ dlogits
            dbout = dlogits.sum(0)
            dh_out = np.zeros_like(h)
            dh_out[-1] = dlogits @ Wout.T
            # backward GRU
            gru_params = {'E':E,'H':H,'Wz':Wz,'Wr':Wr,'Wh':Wh,'bz':bz,'br':br,'bh':bh}
            grads_gru, dx_emb, _ = gru_backward(dh_out, cache, x_emb, gru_params)
            # embedding gradients
            demb = np.zeros_like(emb)
            # dx_emb is (16,B,E), xb is (B,16)
            for step in range(16):
                np.add.at(demb, xb[:,step], dx_emb[step])
            # Adam update
            grads = {'emb':demb, 'Wout':dWout, 'bout':dbout, **grads_gru}
            t += 1
            for k in params:
                g = grads[k]
                np.clip(g, -CLIP, CLIP, out=g)
                m[k] = 0.9*m[k] + 0.1*g
                v[k] = 0.999*v[k] + 0.001*g*g
                m_hat = m[k] / (1 - 0.9**t)
                v_hat = v[k] / (1 - 0.999**t)
                params[k] -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
            # refresh local refs
            emb, Wz, Wr, Wh, bz, br, bh, Wout, bout = (params['emb'], params['Wz'], params['Wr'], params['Wh'],
                                                        params['bz'], params['br'], params['bh'], params['Wout'], params['bout'])
        # validation
        xv_emb = emb[X_va].transpose(1,0,2)
        hv, _ = gru_forward(xv_emb, np.zeros((len(y_va),H),np.float32),
                            {'E':E,'H':H,'Wz':Wz,'Wr':Wr,'Wh':Wh,'bz':bz,'br':br,'bh':bh})
        acc = accuracy(hv[-1] @ Wout + bout, y_va)
        if acc > best_acc:
            best_acc = acc
            best_params = {k:v.copy() for k,v in params.items()}
    return best_acc, best_params

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], np.int64)
    C = card["classes"]; d = card["input"]["bytes"]
    assert C == 65 and d == 16
    n = len(X)
    split = int(0.8 * n)
    idx = np.arange(n)
    rng = np.random.default_rng(SEED)
    rng.shuffle(idx)
    tr_idx, va_idx = idx[:split], idx[split:]
    X_tr, y_tr = X[tr_idx], y[tr_idx]
    X_va, y_va = X[va_idx], y[va_idx]
    best_acc, best_lr, best_ep = -1, 0, 0
    for lr in GRID_LR:
        for ep in GRID_EPOCHS:
            acc, _ = train_eval(X_tr, y_tr, X_va, y_va, lr, ep, np.random.default_rng(SEED))
            if acc > best_acc:
                best_acc, best_lr, best_ep = acc, lr, ep
    # retrain on all data
    _, final_params = train_eval(X, y, X[:1], y[:1], best_lr, best_ep, np.random.default_rng(SEED))
    # pack weights
    emb = final_params['emb']
    Wz, Wr, Wh = final_params['Wz'], final_params['Wr'], final_params['Wh']
    bz, br, bh = final_params['bz'], final_params['br'], final_params['bh']
    Wout, bout = final_params['Wout'], final_params['bout']
    E, H = EMB_DIM, HIDDEN
    magic = 0x47525531
    header = struct.pack("<5i", magic, E, H, C, d)
    body = (emb.astype("<f4").tobytes() +
            Wz.astype("<f4").tobytes() + Wr.astype("<f4").tobytes() + Wh.astype("<f4").tobytes() +
            bz.astype("<f4").tobytes() + br.astype("<f4").tobytes() + bh.astype("<f4").tobytes() +
            Wout.astype("<f4").tobytes() + bout.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-gru inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index 0..64).
 * Weight format matches train.py. */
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

static inline float sigmoid(float x) { return 1.0f/(1.0f+expf(-x)); }
static inline float tanh_f(float x) { return tanhf(x); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t*)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int E = hd[1], H = hd[2], C = hd[3], d = hd[4];
    if (C != 65 || d != 16 || E != 32 || H != 64) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20L + 4L*(256L*E + 3L*(E+H)*H + 3L*H + (long)H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }
    const float *p = (const float*)(hd + 5);
    const float *emb = p; p += 256*E;
    const float *Wz = p; p += (E+H)*H;
    const float *Wr = p; p += (E+H)*H;
    const float *Wh = p; p += (E+H)*H;
    const float *bz = p; p += H;
    const float *br = p; p += H;
    const float *bh = p; p += H;
    const float *Wout = p; p += H*C;
    const float *bout = p;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *h_new = malloc(H*sizeof(float));
    float *z = malloc(H*sizeof(float));
    float *r = malloc(H*sizeof(float));
    float *ht = malloc(H*sizeof(float));
    float *xh = malloc((E+H)*sizeof(float));
    float *logits = malloc(C*sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }
        memset(h, 0, H*sizeof(float));
        for (int step = 0; step < 16; step++) {
            const float *e = emb + xi[step]*E;
            // xh = [e; h]
            memcpy(xh, e, E*sizeof(float));
            memcpy(xh+E, h, H*sizeof(float));
            // z = sigmoid(xh*Wz + bz)
            for (int j = 0; j < H; j++) {
                float sum = bz[j];
                for (int k2 = 0; k2 < E+H; k2++) sum += xh[k2] * Wz[k2*H + j];
                z[j] = sigmoid(sum);
            }
            // r = sigmoid(xh*Wr + br)
            for (int j = 0; j < H; j++) {
                float sum = br[j];
                for (int k2 = 0; k2 < E+H; k2++) sum += xh[k2] * Wr[k2*H + j];
                r[j] = sigmoid(sum);
            }
            // xrh = [e; r*h]
            for (int j = 0; j < H; j++) xh[E+j] = r[j] * h[j];
            // ht = tanh(xrh*Wh + bh)
            for (int j = 0; j < H; j++) {
                float sum = bh[j];
                for (int k2 = 0; k2 < E+H; k2++) sum += xh[k2] * Wh[k2*H + j];
                ht[j] = tanh_f(sum);
            }
            // h = (1-z)*h + z*ht
            for (int j = 0; j < H; j++) h[j] = (1-z[j])*h[j] + z[j]*ht[j];
        }
        // logits = h*Wout + bout
        for (int c = 0; c < C; c++) {
            float sum = bout[c];
            for (int j = 0; j < H; j++) sum += h[j] * Wout[j*C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```