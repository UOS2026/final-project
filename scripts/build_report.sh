#!/bin/bash
# Compile the final report on this PC with TinyTeX (pdfLaTeX) and save the PDFs next to final_report/.
#
#   usage (Git Bash, from the final/ folder):   bash scripts/build_report.sh [en|ko|both]
#   output:                                     final_report_en.pdf, final_report_ko.pdf
#
# The build runs in a temporary copy of final_report/, so no auxiliary file lands in the repo.
# TinyTeX lives in %APPDATA%/TinyTeX and is not on PATH; set TINYTEX_BIN to use another TeX Live.
# Packages added to TinyTeX once with tlmgr (the rest come with TinyTeX-1):
#   silence lineno cleveref enumitem eso-pic caption grfext courier kotex-utf kotex-plain cjk-ko nanumtype1
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
T="${TINYTEX_BIN:-$(cygpath -u "$APPDATA")/TinyTeX/bin/windows}"
[ -x "$T/pdflatex.exe" ] || { echo "pdflatex not found in $T"; exit 1; }
WHAT="${1:-both}"
case "$WHAT" in en) LANGS="en";; ko) LANGS="ko";; both) LANGS="en ko";; *) echo "usage: $0 [en|ko|both]"; exit 1;; esac

B="$(mktemp -d)"
trap 'rm -rf "$B"' EXIT
cp -r "$HERE/final_report/." "$B/"
cd "$B" || exit 1

status=0
for L in $LANGS; do
  M=main_$L
  run() { "$T/pdflatex.exe" -interaction=nonstopmode -halt-on-error $M.tex > $M.run.log 2>&1; }
  fail() { echo "$M: $1"; grep -n "^!" -A6 $M.log | head -30; status=1; }
  run || { fail "pdflatex failed (pass 1)"; continue; }
  "$T/bibtex.exe" $M > $M.bib.log 2>&1 || { echo "$M: bibtex failed"; tail -5 $M.bib.log; status=1; continue; }
  run || { fail "pdflatex failed (pass 2)"; continue; }
  run || { fail "pdflatex failed (pass 3)"; continue; }
  undef=$(grep -cE "Reference .* undefined|Citation .* undefined" $M.log)
  rerun=$(grep -c "Rerun to get" $M.log)
  echo "$M: $(grep -E "^Output written" $M.log)"
  echo "$M: undefined references or citations: $undef, rerun requests: $rerun, bibtex warnings: $(grep -ci warning $M.bib.log)"
  [ "$undef" -eq 0 ] || status=1
  cp $M.pdf "$HERE/final_report_$L.pdf"
done
exit $status
