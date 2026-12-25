#!/bin/bash
# Simulate squash merges onto current main, in the given order. Prints the tree after each step.
cd /home/claude/forge/repo || exit 1
base=$(git rev-parse origin/main)
cur=$base
for n in "$@"; do
  out=$(git merge-tree --write-tree --name-only $cur pr/$n 2>&1); rc=$?
  tree=$(echo "$out" | head -1)
  if [ $rc -ne 0 ]; then echo "#$n CONFLICT"; echo "$out" | sed -n '2,20p'; exit 1; fi
  new=$(git commit-tree $tree -p $cur -m "sim squash #$n")
  echo "#$n ok tree=${tree:0:10} commit=${new:0:10} files=$(git diff --name-only $cur $new | wc -l)"
  cur=$new
done
echo "FINAL $cur $(git rev-parse $cur^{tree})"
