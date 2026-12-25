#!/bin/bash
# Scores the programs that lost their score to a missing M_PI, as propose.yml's score job does, with the fix. No model call.
set -u; W=/home/claude/forge/wt/mpi; PY=/home/claude/forge/venvs/npvenv/bin/python; O=/home/claude/forge/risk/glm/out; mkdir -p $O; cd $W
python3 -c "
import json
for r,k,c in json.load(open('/home/claude/forge/risk/glm/miss.json')):
    if 'M_PI' in c: print(r,k)" > $O/list
while read -r r k; do
  n=prop-$r-$k; d=$O/$n; [ -f $d/result.json ] && continue; mkdir -p $d
  git -C /home/claude/forge/repo show origin/proposals:proposals/$n/reply.md > $d/reply.md
  t=$(git -C /home/claude/forge/repo show origin/proposals:proposals/$n/task)
  st=$(python3 -I runner/proposals/extract.py $d/reply.md runner/candidates/$n | tail -1)
  $PY runner/run.py reproduce --data /home/claude/forge/built --task $t --cand $n --out $d/reproduce.json > $d/reproduce.txt 2>&1
  $PY runner/run.py evaluate --data /home/claude/forge/built --task $t --cand majority label-linear $n --split dev --rounds 3 --out $d/dev.json > $d/dev.txt 2>&1
  python3 -I runner/proposals/judge.py one $n "$st" $d/reproduce.json $d/dev.json $d/result.json $t | cut -c1-420
  rm -rf runner/candidates/$n
done < $O/list
