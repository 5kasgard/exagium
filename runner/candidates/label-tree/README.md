# label-tree (Q104)

One best-first decision tree for fixed-length byte label tasks. The split,
growth, leaf majority, size selection and serialization routines are copied
unchanged from `transfer/families.py` at
`dffb80ec3031d8b65ab4b863931d736a1298dd84`. Choose the size on the final
20% of training rows in file order, at most 2,048 leaves, then refit on all
training rows. This differs from the transfer experiment's seeded random
internal split. No development labels influence training. C inference walks
the same range-test nodes, with the runner's length-prefixed records.

See `experiments/label_tree_candidate/` for source-pinned four-task direct
local evidence, including Cachegrind counts and independent candidate review.
This is a candidate, not yet a named card baseline or production runner result.
