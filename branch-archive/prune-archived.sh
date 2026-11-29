#!/usr/bin/env bash
set -euo pipefail

repository=$1
archive_commit=$2
maintenance_ref=$3
archive_tag=refs/tags/archive/nvfp4-experiments-20261129
expected_count=148
[[ "$maintenance_ref" == refs/heads/maintenance/llmini-nvfp4-cleanup-20261129 ]]

leases=("--force-with-lease=$maintenance_ref:$archive_commit")
refspecs=("$archive_commit:$archive_tag" ":$maintenance_ref")
count=0
while IFS=$'\t' read -r sha ref; do
    [[ "$sha" =~ ^[0-9a-f]{40}$ ]]
    [[ "$ref" =~ ^refs/heads/nvfp4-[a-z0-9-]+$ ]]
    git -C "$repository" merge-base --is-ancestor "$sha" "$archive_commit"
    leases+=("--force-with-lease=$ref:$sha")
    refspecs+=(":$ref")
    count=$((count + 1))
done < <(git -C "$repository" show "$archive_commit:branch-archive/prune-plan.tsv")
[[ "$count" == "$expected_count" ]]

# Publish the archive and remove the old names in the same server transaction.
git -C "$repository" push --atomic "${leases[@]}" origin "${refspecs[@]}"
