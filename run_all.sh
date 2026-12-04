#!/usr/bin/env bash
# Runs instances in every combination of mode, precutting, seperator and update, and puts the results in one csv file.
# The script can be stopped at any moment and started again with the same command, it then continues where it stopped,
# because a run only gets into the csv file when it is finished. A run that was busy when you stopped starts again.
#
# Usage: ./run_all.sh [-r REPEATS] [-j JOBS] [-t TIME_LIMIT] [-l] [-o OUT_DIR] [instance ...]
#   -r  how many times every combination is run (default 1)
#   -j  how many runs at the same time (default 1), keep this lower than the number of cores
#   -t  time limit of SCIP in seconds per run (default 3600)
#   -l  also run the LP method (default only GS, LP is slow)
#   -o  the folder for the results (default results/all), use the same folder to continue
#   without instances it runs all of the instances in initialized_instances, the smallest first
#
# To pause without losing the run that is busy: touch the file PAUSE in the OUT_DIR, the runs that are busy
# finish and no new ones start. Remove the file and start the script again to continue.
#
# Example: ./run_all.sh -r 3 -j 2 -t 600 ofl_3_100i ofl_4_100i

# bash run_all.sh -j 2 -t 600

# caffeinate -i bash run_all.sh -j 2 -o results/final

REPEATS=1; JOBS=1; TIME_LIMIT=3600; LP=1; OUT_DIR="results/all"
while getopts "r:j:t:go:" opt; do
    case "$opt" in
        r) REPEATS="$OPTARG" ;;
        j) JOBS="$OPTARG" ;;
        t) TIME_LIMIT="$OPTARG" ;;
        g) LP=0 ;;
        o) OUT_DIR="$OPTARG" ;;
        *) echo "Unknown option" >&2; exit 1 ;;
    esac
done
shift $((OPTIND - 1))

cd "$(dirname "$0")" || exit 1
PYTHON="${PYTHON:-$(command -v python3 || command -v python)}"
mkdir -p "$OUT_DIR"
CSV="${OUT_DIR}/summary.csv"
[ -f "$CSV" ] || echo "instance,mode,precutting,seperator,update,repeat,status,time,L,nodes,gap,subproblems" > "$CSV"

if [ $# -eq 0 ]; then
    INSTANCES=($(ls initialized_instances/*/*.gms | xargs -n 1 basename | sed 's/\.gms$//' | sort -t_ -k3,3n -k2,2n -k3,3))
else
    INSTANCES=("$@")
fi

# One run, the line for the csv is only added when the run is finished
one_run() {
    INST=$1; MODE=$2; PRE=$3; SEP=$4; UPD=$5; REP=$6
    [ -f "${OUT_DIR}/PAUSE" ] && return 0
    KEY="${INST},${MODE},${PRE},${SEP},${UPD},${REP},"
    grep -q -F "$KEY" "$CSV" && return 0
    # Skip the combination when it ran into the time limit on an instance with the same number of communities and fewer facilities
    if awk -F, -v inst="$INST" -v m="$MODE" -v p="$PRE" -v s="$SEP" -v u="$UPD" '
        BEGIN { split(inst, b, "_"); f = b[2]; c = b[3]; sub(/[a-z]+$/, "", c) }
        { split($1, a, "_"); ca = a[3]; sub(/[a-z]+$/, "", ca)
          if ($7 == "timelimit" && ca == c && a[2] + 0 < f + 0 && $2 == m && $3 == p && $4 == s && $5 == u) found = 1 }
        END { exit !found }' "$CSV"; then
        echo "Skipping ${KEY%,}, this combination hit the time limit on an instance with fewer facilities"
        echo "${KEY}skipped,,,,," >> "$CSV"
        return 0
    fi
    FILE="${OUT_DIR}/${INST}_mode${MODE}_pre${PRE}_sep${SEP}_upd${UPD}_rep${REP}.txt"
    echo "Running ${KEY%,}"
    # The time limit is for the whole run, also for the initial solution and the hulls, the timeout is only there in case something hangs
    "$PYTHON" -u run_OFLP.py "$INST" --mode "$MODE" --precutting "$PRE" --seperator "$SEP" --update "$UPD" --time-limit "$TIME_LIMIT" > "$FILE" 2>&1
    STATUS=$(grep "^Status:" "$FILE" | tail -1 | sed 's/^Status: \([a-z]*\),.*/\1/')
    TIME=$(grep "^Status:" "$FILE" | tail -1 | sed 's/.*total time: \([0-9.]*\) s.*/\1/')
    L=$(grep "^Objective L" "$FILE" | tail -1 | sed 's/.*: //')
    NODES=$(grep "^Nodes:" "$FILE" | tail -1 | sed 's/^Nodes: //')
    GAP=$(grep "^Gap:" "$FILE" | tail -1 | sed 's/^Gap: //')
    SUBS=$(grep "^Subproblems:" "$FILE" | tail -1 | sed 's/^Subproblems: //; s/ of /\//')
    if [ -n "$STATUS" ]; then
        echo "${KEY}${STATUS},${TIME},${L},${NODES},${GAP},${SUBS}" >> "$CSV"
    else
        echo "Run ${KEY%,} did not finish, see ${FILE}" >&2
    fi
}
export -f one_run
export OUT_DIR CSV PYTHON TIME_LIMIT

# All combinations, update 2 (from the last hull) only exists for GS
COMBOS=()
for INST in "${INSTANCES[@]}"; do
    for REP in $(seq 1 "$REPEATS"); do
        for PRE in 0 1; do
            for SEP in 0 1; do
                for UPD in 0 1 2; do
                    COMBOS+=("$INST 1 $PRE $SEP $UPD $REP")
                done
                if [ "$LP" -eq 1 ]; then
                    for UPD in 0; do
                        COMBOS+=("$INST 0 $PRE $SEP $UPD $REP")
                    done
                fi
            done
        done
    done
done

printf '%s\n' "${COMBOS[@]}" | xargs -P "$JOBS" -L 1 bash -c 'one_run $0 $1 $2 $3 $4 $5'
if [ -f "${OUT_DIR}/PAUSE" ]; then
    echo "Paused, remove ${OUT_DIR}/PAUSE and start the script again to continue."
else
    echo "Done, the results are in ${CSV}"
fi
