#!/usr/bin/env bash
set -e

git status -s
echo

read -rp "Files to stage [. for all]: " files
files=${files:-.}

read -rp "Commit message: " message
if [ -z "$message" ]; then
    echo "Commit message cannot be empty."
    exit 1
fi

current_branch=$(git branch --show-current)
read -rp "Branch [$current_branch]: " branch
branch=${branch:-$current_branch}

git add $files
git commit -m "$message"
git push -u origin "$branch"
