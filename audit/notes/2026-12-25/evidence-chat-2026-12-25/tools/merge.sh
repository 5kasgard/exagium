#!/bin/bash
# merge.sh PR FULL_SHA EXPECTED_TREE SINCE "what the separate check showed": squash-merge one PR, only if nothing moved since it was checked, and
# nobody wrote after SINCE on it or on another open PR that changes one of the same files (related.sh; #696 went in 90 s after a review on #739)
set -u; unset GH_TOKEN; R=repos/5kasgard/exagium; n=$1; sha=$2; tree=$3; since=$4; note=$5
said=$(/home/claude/forge/related.sh $n "$since") || { echo "#$n STOP: could not read the comments"; exit 1; }
[ -z "$said" ] || { echo "#$n STOP: written since $since:"; echo "$said"; exit 1; }
for i in $(seq 1 15); do j=$(gh api $R/pulls/$n) || exit 1; [ "$(jq -r .mergeable <<<"$j")" != null ] && break; sleep 4; done   # GitHub works this out again after every merge
st=$(jq -r '"\(.state) \(.draft) \(.head.sha) \(.base.ref) \(.mergeable) \(.mergeable_state)"' <<<"$j")
[ "$st" = "open false $sha main true clean" ] || { echo "#$n STOP: $st"; exit 1; }
u=$(gh api "$R/commits/$sha/check-runs" -q '[.check_runs[] | "\(.name)=\(.conclusion // .status)"] | sort | join(" ")')
[[ " $u " == *" unit=success "* && " $u " == *" workflow-audit=success "* && "$(tr ' ' '\n' <<<"$u" | grep -vc '=success$')" = 0 ]] || { echo "#$n STOP: checks $u"; exit 1; }   # every check that ran must have passed
last=$(gh api "$R/issues/$n/comments" -q '[.[].created_at] | max // "none"'); rev=$(gh api "$R/pulls/$n/reviews" -q length)
title="$(jq -r .title <<<"$j") (#$n)"
body="$(gh api "$R/pulls/$n/commits?per_page=100" -q '.[] | select(.parents | length < 2) | "* \(.commit.message)\n"')

Checked before the merge, at $sha: $note
Merged by Claude Opus 5.6 (claude-opus-5-6) on the owner's approval in chat, 2026-12-24 10:21 Brisbane."
out=$(gh api -X PUT $R/pulls/$n/merge -f merge_method=squash -f sha="$sha" -f commit_title="$title" -f commit_message="$body" 2>&1) || { echo "#$n FAILED: $out"; exit 1; }
m=$(jq -r .sha <<<"$out"); t=$(gh api $R/git/commits/$m -q .tree.sha)
echo "#$n merged as ${m:0:10}; last comment $last, reviews $rev; tree ${t:0:10} $([ "${t:0:10}" = "$tree" ] && echo 'same as tested' || echo "NOT THE TESTED TREE $tree")"
[ "${t:0:10}" = "$tree" ]
