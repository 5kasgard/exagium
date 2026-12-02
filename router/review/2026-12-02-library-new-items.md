You review proposed work items for an open project that measures AI/ML parts (models, solvers, learners) under one
task contract: candidates train with numpy only and infer in C, inside a jail (no fork, no sockets, CPU 120 s,
memory capped), and are ranked by accuracy and counted instructions. Results so far cover 5 tasks (digits, census
tabular, next-character text, a drifting stream, planted 3-SAT).

For each item below, answer KEEP, DEFER, MERGE (name what with) or CUT, with one sentence of reason grounded in
evidence or a stated assumption. Do not guess who proposed it. Say if a cheaper test would answer the same question.

Item A (new direction). Measurement lanes: keep the pure lane (numpy train, C infer, exact instruction counts,
bitwise reproduction) unchanged, and add a "framework" lane for CPU frameworks (scikit-learn, PyTorch, ONNX
Runtime) with weaker, stated claims (wall time, peak memory, reproduction within tolerance), so the collection can
hold the parts the field actually uses. First test: run a scikit-learn gradient-boosting train and predict on the
census task inside the existing jail unchanged and record each refusal (imports, threads or fork, memory limit,
CPU time). Rule: holds if it runs with no jail change; otherwise the list of refusals is what the lane must relax,
each a change to a guarded path.
