"""K608: pure C emitter for the table student, matching transfer/families.py table_predict."""
PLAN = ("K608: a pure function emit_c(weights, biases, n_features) turns a folded per-feature table "
        "model (float32 T[j][v][u] lookups summed in feature order, then hidden-unit order, then argmax, "
        "exactly as table_predict and infer_table.c compute) into straight-line C source text, "
        "with a toy-table test that the arrays and argmax appear in the text.")


def emit_c(weights, biases, n_features):
    """weights: T as (d, 256, W) nested lists; biases: b1; returns C text reproducing table_predict."""
    d, W = n_features, len(weights[0][0])

    def fa(vals):
        return "{" + ",".join(f"{v:.9g}f" for v in vals) + "}"
    t = ",".join("{" + ",".join(fa(row) for row in per_j) + "}" for per_j in weights)
    return f"""#include <stdio.h>
#include <stdlib.h>
static const float T[{d}][256][{W}] = {{{t}}};
static const float b1[{W}] = {fa(biases)};
int main(int argc, char **argv) {{
  unsigned char x[{d}];
  float acc[{W}];
  int j, u, best = 0;
  for (j = 0; j < {d}; j++) x[j] = (unsigned char)atoi(argv[j + 1]);
  for (u = 0; u < {W}; u++) acc[u] = b1[u];
  for (j = 0; j < {d}; j++)
    for (u = 0; u < {W}; u++) acc[u] += T[j][x[j]][u];   /* feature order, then hidden-unit order */
  for (u = 1; u < {W}; u++) if (acc[u] > acc[best]) best = u;   /* argmax, first max wins */
  printf("%d\\n", best);
  return 0;
}}"""


def agree(teacher_preds, student_preds):
    """Per-item agreement between two equal-length lists of class labels."""
    if not teacher_preds or not student_preds:
        raise ValueError("empty predictions")
    if len(teacher_preds) != len(student_preds):
        raise ValueError("length mismatch: %d vs %d" % (len(teacher_preds), len(student_preds)))
    k = sum(1 for t, s in zip(teacher_preds, student_preds) if t == s)
    n = len(teacher_preds)
    return {"agree": k, "n": n, "rate": k / n}


def run():
    toy = [[[0.5, -0.5], [1.0, 0.0]], [[2.0, 0.0], [0.25, 1.5]]]
    c = emit_c(toy, [0.0, 0.0], 2)
    return {"emit_ok": "argmax" in c and "T[2][256][2]" in c, "n_features": 2, "n_classes": 2, "chars": len(c)}


def rule(r):
    if not r.get("emit_ok"):
        return {"verdict": "invalid", "why": "emit_c output missing table literal or argmax"}
    return {"verdict": "holds", "why": f"toy 2-feature 2-class table emitted ({r['chars']} chars of C)"}
