```hypothesis
Family: label-fm2 (binary factorization machine of degree 2).
Why: The Adult dataset has mixed ordinal/categorical features; pairwise interactions capture non-linear effects that linear models miss, while FM's factorization keeps parameters and inference cost low (O(d·k) with k=8). Beats label-linear by modeling feature crosses without the cost of a full MLP.
Failure signal: If dev accuracy ≤ 0.8524 (label-linear) or inference cost > 2× label-linear, the factorization adds complexity without sufficient gain.
``````python
"""Factorization Machine (degree 2) for binary label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Trains on tuning split (last 20% of train.in) to choose k in {4,8} and lr in {0.01,0.005},
then retrains on all data. Exports binary weights: magic 0x464D3231, d, k, num_ordinal,
feature_types[d], mean/std per ordinal, bias, linear weights, embeddings."""
import json, math, struct, sys

import numpy as np

SEED = 1
BATCH = 64
L2 = 1e-4
MAX_EPOCHS_TUNE = 30
MAX_EPOCHS_FULL = 50
K_CHOICES = [4, 8]
LR_CHOICES = [0.01, 0.005]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class FMModel:
    def __init__(self, d, feature_types, ordinal_idx, k, rng):
        self.d = d
        self.feature_types = feature_types  # 0 ordinal, 1 categorical
        self.ordinal_idx = ordinal_idx      # list of indices of ordinal features
        self.k = k
        self.rng = rng
        self.bias = 0.0
        self.linear = []   # per feature: ordinal->(1,), categorical->(256,)
        self.embed = []    # per feature: ordinal->(k,), categorical->(256,k)
        for t in feature_types:
            if t == 0:
                self.linear.append(np.zeros(1, np.float32))
                self.embed.append(rng.normal(0, 0.01, k).astype(np.float32))
            else:
                self.linear.append(rng.normal(0, 0.01, 256).astype(np.float32))
                self.embed.append(rng.normal(0, 0.01, (256, k)).astype(np.float32))
        # Adam state
        self.m = []; self.v = []
        for arr in [self.bias] + self.linear + self.embed:
            if np.isscalar(arr):
                self.m.append(np.zeros(1, np.float32)); self.v.append(np.zeros(1, np.float32))
            else:
                self.m.append(np.zeros_like(arr)); self.v.append(np.zeros_like(arr))

    def _unpack_params(self):
        """Return flat list of parameter arrays in order: bias, linear..., embed..."""
        params = [np.array([self.bias], np.float32)]
        params.extend(self.linear)
        params.extend(self.embed)
        return params

    def _pack_params(self, params):
        self.bias = params[0][0]
        idx = 1
        for i in range(self.d):
            self.linear[i][:] = params[idx]; idx += 1
        for i in range(self.d):
            self.embed[i][:] = params[idx]; idx += 1

    def forward(self, X_batch, ordinal_means, ordinal_stds):
        """X_batch: (B, d) uint8. Returns scores (B,), and caches for backward."""
        B = X_batch.shape[0]
        # scaled values for ordinal features
        X_scaled = np.zeros((B, len(self.ordinal_idx)), np.float32)
        for idx, j in enumerate(self.ordinal_idx):
            X_scaled[:, idx] = (X_batch[:, j].astype(np.float32) - ordinal_means[idx]) / ordinal_stds[idx]

        linear_sum = np.full(B, self.bias, np.float32)
        sum_v = np.zeros((B, self.k), np.float32)
        sum_sq = np.zeros((B, self.k), np.float32)
        # We'll also store v_i for each feature for backward
        v_list = []
        linear_contribs = []  # per feature (B,)

        ord_ptr = 0
        for j in range(self.d):
            if self.feature_types[j] == 0:  # ordinal
                x = X_scaled[:, ord_ptr]  # (B,)
                w = self.linear[j][0]
                linear_contrib = w * x
                linear_sum += linear_contrib
                linear_contribs.append(linear_contrib)
                e = self.embed[j]  # (k,)
                v = x[:, None] * e[None, :]  # (B, k)
                v_list.append(v)
                sum_v += v
                sum_sq += v * v
                ord_ptr += 1
            else:  # categorical
                idxs = X_batch[:, j]  # (B,) uint8
                w = self.linear[j][idxs]  # (B,)
                linear_contrib = w
                linear_sum += linear_contrib
                linear_contribs.append(linear_contrib)
                e = self.embed[j][idxs]  # (B, k)
                v_list.append(e)
                sum_v += e
                sum_sq += e * e

        interaction = 0.5 * np.sum(sum_v * sum_v - sum_sq, axis=1)
        scores = linear_sum + interaction
        cache = (X_batch, X_scaled, v_list, linear_contribs, sum_v, sum_sq)
        return scores, cache

    def backward(self, cache, g, ordinal_means, ordinal_stds):
        """g: (B,) gradient dL/dscore. Returns list of gradient arrays matching params order."""
        X_batch, X_scaled, v_list, linear_contribs, sum_v, sum_sq = cache
        B = X_batch.shape[0]
        grads = []
        # bias
        grads.append(np.array([np.sum(g)], np.float32))
        ord_ptr = 0
        for j in range(self.d):
            if self.feature_types[j] == 0:
                x = X_scaled[:, ord_ptr]  # (B,)
                # linear weight gradient
                grad_linear = np.sum(g * x).astype(np.float32)
                grads.append(np.array([grad_linear], np.float32))
                # embedding gradient
                v = v_list[j]  # (B, k)
                # dL/de = sum_b g_b * x_b * (sum_v_b - v_b)
                diff = sum_v - v  # (B, k)
                grad_embed = np.sum(g[:, None] * diff * x[:, None], axis=0).astype(np.float32)
                grads.append(grad_embed)
                ord_ptr += 1
            else:
                idxs = X_batch[:, j]  # (B,)
                # linear weight gradient: accumulate per category
                grad_linear = np.zeros(256, np.float32)
                np.add.at(grad_linear, idxs, g)
                grads.append(grad_linear)
                # embedding gradient
                e = self.embed[j]  # (256, k)
                grad_embed = np.zeros_like(e, dtype=np.float32)
                diff = sum_v - v_list[j]  # (B, k)
                for b in range(B):
                    idx = idxs[b]
                    grad_embed[idx] += g[b] * diff[b]
                grads.append(grad_embed.astype(np.float32))
        return grads

    def update_adam(self, grads, t, lr):
        params = self._unpack_params()
        for i, (p, gr) in enumerate(zip(params, grads)):
            m = self.m[i]; v = self.v[i]
            m *= 0.9; m += 0.1 * gr
            v *= 0.999; v += 0.001 * gr * gr
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        # add L2 regularization
        for i, p in enumerate(params):
            if i == 0:  # bias
                continue
            p -= lr * L2 * p
        self._pack_params(params)

    def predict(self, X_batch, ordinal_means, ordinal_stds):
        scores, _ = self.forward(X_batch, ordinal_means, ordinal_stds)
        return (scores > 0).astype(np.int64)

    def accuracy(self, X, y, ordinal_means, ordinal_stds):
        n = X.shape[0]
        correct = 0
        for s in range(0, n, BATCH):
            Xb = X[s:s+BATCH]
            yb = y[s:s+BATCH]
            pred = self.predict(Xb, ordinal_means, ordinal_stds)
            correct += np.sum(pred == yb)
        return correct / n


def train_fm(X_train, y_train, X_val, y_val, feature_types, ordinal_idx, k, lr, epochs, rng):
    model = FMModel(X_train.shape[1], feature_types, ordinal_idx, k, rng)
    # compute ordinal stats on training set
    ordinal_means = np.zeros(len(ordinal_idx), np.float32)
    ordinal_stds = np.ones(len(ordinal_idx), np.float32)
    for idx, j in enumerate(ordinal_idx):
        vals = X_train[:, j].astype(np.float32)
        ordinal_means[idx] = vals.mean()
        ordinal_stds[idx] = vals.std() or 1.0

    n = X_train.shape[0]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb = X_train[idx]
            yb = y_train[idx]
            scores, cache = model.forward(Xb, ordinal_means, ordinal_stds)
            p = sigmoid(scores)
            g = p - yb
            grads = model.backward(cache, g, ordinal_means, ordinal_stds)
            t += 1
            model.update_adam(grads, t, lr)
    val_acc = model.accuracy(X_val, y_val, ordinal_means, ordinal_stds)
    return model, val_acc, ordinal_means, ordinal_stds


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    feature_types = [0 if t == "ordinal" else 1 for t in card["input"]["types"]]
    ordinal_idx = [i for i, t in enumerate(feature_types) if t == 0]

    n = X.shape[0]
    val_size = n // 5
    train_idx = np.arange(n - val_size)
    val_idx = np.arange(n - val_size, n)
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_model = None
    best_ordinal_means = None
    best_ordinal_stds = None
    best_k = None
    best_lr = None

    for k in K_CHOICES:
        for lr in LR_CHOICES:
            model, val_acc, o_means, o_stds = train_fm(X_train, y_train, X_val, y_val,
                                                       feature_types, ordinal_idx, k, lr,
                                                       MAX_EPOCHS_TUNE, rng)
            print(f"k={k} lr={lr} val_acc={val_acc:.4f}", file=sys.stderr)
            if val_acc > best_acc:
                best_acc = val_acc
                best_model = model
                best_ordinal_means = o_means
                best_ordinal_stds = o_stds
                best_k = k
                best_lr = lr

    print(f"Best: k={best_k} lr={best_lr} val_acc={best_acc:.4f}", file=sys.stderr)

    # Retrain on full data
    full_model, _, o_means, o_stds = train_fm(X, y, X_val, y_val,  # val not used, just for stats
                                              feature_types, ordinal_idx, best_k, best_lr,
                                              MAX_EPOCHS_FULL, rng)
    # Recompute ordinal stats on full data
    ordinal_means = np.zeros(len(ordinal_idx), np.float32)
    ordinal_stds = np.ones(len(ordinal_idx), np.float32)
    for idx, j in enumerate(ordinal_idx):
        vals = X[:, j].astype(np.float32)
        ordinal_means[idx] = vals.mean()
        ordinal_stds[idx] = vals.std() or 1.0

    # Pack weights
    # magic, d, k, num_ordinal, feature_types[d], ordinal_means, ordinal_stds, bias, linear, embed
    magic = 0x464D3231
    num_ordinal = len(ordinal_idx)
    # feature types as bytes
    ft_bytes = bytes(feature_types)
    # linear weights flat
    linear_flat = []
    for j in range(d):
        if feature_types[j] == 0:
            linear_flat.append(full_model.linear[j][0])
        else:
            linear_flat.extend(full_model.linear[j].tolist())
    # embeddings flat
    embed_flat = []
    for j in range(d):
        if feature_types[j] == 0:
            embed_flat.extend(full_model.embed[j].tolist())
        else:
            embed_flat.extend(full_model.embed[j].flatten().tolist())

    out = struct.pack("<4i", magic, d, best_k, num_ordinal)
    out += ft_bytes
    for m, s in zip(ordinal_means, ordinal_stds):
        out += struct.pack("<ff", m, s)
    out += struct.pack("<f", full_model.bias)
    out += np.array(linear_flat, dtype=np.float32).tobytes()
    out += np.array(embed_flat, dtype=np.float32).tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```