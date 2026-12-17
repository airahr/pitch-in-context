#!/bin/bash
# Runs the analysis scripts in scripts/ in name order, keeps the Mac awake,
# and writes one log per step. Steps are found automatically, so new scripts
# need no change here.
#
# A step counts as done when it last finished without error; that is recorded
# in output/.done/<script name>. Done steps are skipped.
#
#   ./run_all.sh                 run every step that is not done yet
#   ./run_all.sh 03e             run steps whose name starts with 03e (always reruns)
#   ./run_all.sh --force         rerun every step
#   ./run_all.sh --mark 01 02c   mark steps as done without running them
#   ./run_all.sh --list          show steps and whether they are done
#
# Scripts in scripts/archive/ or whose name starts with "_" are ignored.

cd "$(dirname "$0")"
mkdir -p output/logs output/.done

steps=$(ls scripts/*.R 2>/dev/null | xargs -n1 basename | grep -v '^_' | sed 's/\.R$//' | sort)

case "$1" in
  --list)
    for s in $steps; do
      [ -f "output/.done/$s" ] && echo "done   $s ($(cat output/.done/$s))" || echo "todo   $s"
    done
    exit 0 ;;
  --mark)
    shift
    for p in "$@"; do
      for s in $steps; do
        [[ "$s" == "$p"* ]] && date "+%Y-%m-%d %H:%M" > "output/.done/$s" && echo "marked $s"
      done
    done
    exit 0 ;;
esac

FORCE=0; ONLY=""
[ "$1" == "--force" ] && FORCE=1
[ -n "$1" ] && [ "$1" != "--force" ] && ONLY="$1"

run_steps() {
  local ran=0
  for s in $steps; do
    if [ -n "$ONLY" ]; then
      [[ "$s" != "$ONLY"* ]] && continue
    elif [ $FORCE -eq 0 ] && [ -f "output/.done/$s" ]; then
      echo "skip  $s (done)"; continue
    fi
    ran=1
    log="output/logs/${s}_$(date +%Y%m%d_%H%M).log"
    echo "run   $s  -> $log"
    start=$(date +%s)
    if ! Rscript "scripts/$s.R" > "$log" 2>&1; then
      echo "FAILED $s. Last lines of the log:"; tail -20 "$log"; exit 1
    fi
    date "+%Y-%m-%d %H:%M" > "output/.done/$s"
    echo "done  $s in $(( ($(date +%s) - start) / 60 )) min"
  done
  [ $ran -eq 0 ] && echo "Nothing to run. (No step matches '$ONLY', or all steps are done.)"
  return 0
}

# caffeinate -i keeps the system awake until the steps finish.
caffeinate -i bash -c "steps='$steps'; FORCE=$FORCE; ONLY='$ONLY'; $(declare -f run_steps); run_steps"
