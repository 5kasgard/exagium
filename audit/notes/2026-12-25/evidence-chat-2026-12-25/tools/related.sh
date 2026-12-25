#!/bin/bash
# related.sh PR SINCE [UNTIL] [open|all]: comments and reviews written after SINCE on this PR or on any other PR that changes one of the same files
set -u; unset GH_TOKEN; R=repos/5kasgard/exagium; n=$1; since=$2; until=${3:-9999}; state=${4:-open}
files=$(gh api "$R/pulls/$n/files?per_page=100" -q '.[].filename' | sort -u) || exit 2
for m in $n $(gh api "$R/pulls?state=$state&sort=updated&direction=desc&per_page=60" -q ".[] | select(.number != $n) | .number"); do
  if [ "$m" != "$n" ]; then shared=$(comm -12 <(echo "$files") <(gh api "$R/pulls/$m/files?per_page=100" -q '.[].filename' | sort -u) | head -3 | tr '\n' ' '); [ -n "$shared" ] || continue; else shared="(the PR itself)"; fi
  { gh api "$R/issues/$m/comments?per_page=100" -q '.[] | "\(.created_at)\t\(.body[0:110] | gsub("[\n\t]"; " "))"'
    gh api "$R/pulls/$m/reviews?per_page=100" -q '.[] | "\(.submitted_at)\treview \(.state): \(.body[0:100] | gsub("[\n\t]"; " "))"'
    gh api "$R/pulls/$m/comments?per_page=100" -q '.[] | "\(.created_at)\tline comment: \(.body[0:100] | gsub("[\n\t]"; " "))"'; } | awk -F'\t' -v s="$since" -v u="$until" -v m="$m" -v f="$shared" '$1 > s && $1 < u {print "#" m " " f "| " $1 " " $2; k=1} END {exit 0}'
done
