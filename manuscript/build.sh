#!/usr/bin/env bash
# Build the clean manuscript (main.pdf) and the version with revised material
# in blue (main_highlighted.pdf) from the same source.
set -euo pipefail
cd "$(dirname "$0")"
run() { pdflatex -interaction=nonstopmode -halt-on-error "$@" >/dev/null; }
run main.tex && run main.tex
run -jobname=main_highlighted "\def\HIGHLIGHT{1}\input{main.tex}"
run -jobname=main_highlighted "\def\HIGHLIGHT{1}\input{main.tex}"
if grep -E "undefined|Warning: (Reference|Citation)" main.log; then
  echo "unresolved references" >&2; exit 1
fi
rm -f ./*.aux ./*.log ./*.out
echo "built manuscript/main.pdf and manuscript/main_highlighted.pdf"
