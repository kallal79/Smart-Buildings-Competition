#!/usr/bin/env bash
# push a submission notebook, wait for its run, check it wrote submission.parquet, then submit it
#   bash push_and_submit.sh KERNEL_DIR "submission message"
set -uo pipefail
k="/c/Users/USER/OneDrive/Desktop/3RAM/casmi26/.venv/Scripts/kaggle.exe"
comp="neurips-2026-smart-buildings"
dir="$1"; msg="$2"
ref=$(grep -o '"id": *"[^"]*"' "$dir/kernel-metadata.json" | cut -d'"' -f4)

for try in 1 2 3; do
  out=$("$k" kernels push -p "$dir" 2>&1); echo "$out"
  ver=$(echo "$out" | grep -o 'version [0-9]*' | grep -o '[0-9]*')
  [ -n "$ver" ] && break
  sleep 60
done
[ -z "${ver:-}" ] && { echo "PUSH FAILED"; exit 1; }
echo "pushed $ref version $ver"

# the commit run plays the one shipped evaluation scenario (30 days); allow up to 6 hours
for i in $(seq 1 360); do
  s=$("$k" kernels status "$ref" 2>&1 | tail -1)
  case "$s" in
    *COMPLETE*) echo "$s"; break ;;
    *ERROR*|*CANCEL*) echo "$s"; "$k" kernels output "$ref" -p "$dir/out" --file-pattern '\.log$' >/dev/null 2>&1; tail -c 3000 "$dir"/out/*.log; exit 1 ;;
  esac
  sleep 60
done
case "$s" in *COMPLETE*) ;; *) echo "TIMED OUT: $s"; exit 1 ;; esac

mkdir -p "$dir/out"
"$k" kernels output "$ref" -p "$dir/out" --file-pattern 'submission\.parquet|\.log$' 2>&1 | tail -2
ls -la "$dir/out"
[ -s "$dir/out/submission.parquet" ] || { echo "NO submission.parquet IN OUTPUT"; exit 1; }
grep -o '\[gateway\][^"]*' "$dir"/out/*.log | tail -5

"$k" competitions submit "$comp" -k "$ref" -v "$ver" -f submission.parquet -m "$msg" 2>&1
echo "SUBMITTED $ref v$ver"
