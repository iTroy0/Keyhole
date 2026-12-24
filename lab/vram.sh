#!/usr/bin/env bash
# The runs of results/placement.md: what another program's use of the GPU's memory does to an
# engine, and how an engine is ended. Each mode is one rig job, from the root of a checkout with
# the engine built (it builds vramtake too); logs go to results/cache/vram-yield/NAME.*.
#
#   bash lab/vram.sh press NAME MODEL TOKENS SECONDS [ENGINE FLAGS]   # an engine writes at a context of 131,072
#        while vramtake takes VRAM beside it (VRAMTAKE: its flags, e.g. "--halve --wait 8 --step-mb 128 --every 2")
#   bash lab/vram.sh idle NAME TRIES [ENGINE FLAGS]                   # an 8-bit server, a short reply, idle; then
#        1.2 GB taken in 4 s beside it; each try once, stopping at the first live kernel report
#   bash lab/vram.sh ends NAME N SECONDS [ENGINE FLAGS]               # N engines started, written with, and ended
#        at a random moment (ASK=1: the stop asked first, as code.sh and rig.sh do; else bash's kill alone),
#        each followed by a look for a new live kernel report; stops at the STOP_AT-th (2)
#   [CTX=N] bash lab/vram.sh spares NAME MODEL "SPARES" [ENGINE FLAGS]  # the speed run of record at each
#        KEYHOLE_SPARE_GB of SPARES
#
# A live kernel report is what Windows Error Reporting writes of a GPU engine's timeout (code 141 here);
# its first report in the Application log is the time it is known by.
set -u
mode=$1; shift
W=$PWD
MAIN=${MAIN:-$(dirname "$(git rev-parse --path-format=absolute --git-common-dir 2>/dev/null || echo "$W/.git")")}
C=$MAIN/results/cache
E=$W/engine/target/release/keyhole-engine.exe
T=$W/engine/target/release/vramtake.exe
WARM=$W/engine/fixtures/qwen-warm-wiki-1200.bin
out=$C/vram-yield; mkdir -p "$out"
now() { date +%T.%N | cut -c1-12; }
# The live kernel reports the Application log names since this run began, one name a line.
reports() {
    powershell.exe -NoProfile -Command "Get-WinEvent -FilterHashtable @{LogName='Application'; Id=1001; StartTime=(Get-Date).AddHours(-3)} -ErrorAction SilentlyContinue | Where-Object { \$_.Message -match 'LiveKernelEvent' } | ForEach-Object { if ((\$_.Message -replace '\s+',' ') -match 'LiveKernelReports\\\\([^ ]+?\.dmp)') { \$matches[1] } } | Sort-Object -Unique" | tr -d '\r' | sort
}
fresh() { comm -13 <(echo "$1") <(echo "$2") | tr '\n' ' '; }
case $mode in
press)
    name=$1 model=$2 tokens=$3 budget=$4; shift 4
    log=$out/$name.engine.log rec=$out/$name.take.log start=$SECONDS stop=$out/$name.stop
    rm -f "$stop"
    KEYHOLE_STOP=$stop KEYHOLE_BUDGET=1 KEYHOLE_TIMES=1 "$E" run "$model" "$WARM" "$C/qwen-engine/code.bin" --tokens "$tokens" --ctx 131072 --ram-gb 24 "$@" > "$log" 2>&1 &
    pid=$!
    until grep -q "^budget at" "$log" 2>/dev/null; do
        sleep 0.5
        kill -0 $pid 2>/dev/null || { echo "the engine ended before it wrote"; tail -5 "$log"; exit 1; }
    done
    echo "writing from $((SECONDS - start)) s of the job on"
    left=$((budget - (SECONDS - start) - 10))
    "$T" --log "$log" --seconds $((left - ${AFTER:-15})) --after "${AFTER:-15}" ${VRAMTAKE:-} > "$rec" 2>&1
    touch "$stop"
    for _ in $(seq 30); do kill -0 $pid 2>/dev/null || break; sleep 0.1; done
    kill $pid 2>/dev/null; wait $pid 2>/dev/null
    grep -m2 -E "experts in VRAM|VRAM: " "$log"
    cat "$rec" ;;
idle)
    name=$1 tries=$2; shift 2
    model=$MAIN/models/Qwen3.8-Flash-Next-GGUF/Qwen3.8-Flash-Next-Q8_0-00001-of-00002.gguf
    log=$out/$name.engine.log rec=$out/$name.idle.log port=$((18000 + RANDOM % 1000))
    known=$(reports)
    rm -f "$out/$name.stop"
    KEYHOLE_STOP=$out/$name.stop KEYHOLE_BUDGET=1 KEYHOLE_TIMES=1 KEYHOLE_TURNS=1 "$E" serve "$model" "$WARM" --ctx 131072 --ram-gb 24 --port $port "$@" > "$log" 2>&1 &
    pid=$!
    until grep -q "^serving" "$log" 2>/dev/null; do sleep 0.3; kill -0 $pid 2>/dev/null || { tail -3 "$log"; exit 1; }; done
    echo "$(now) serving: $(grep -m1 'experts in VRAM' "$log")" | tee "$rec"
    ask() { curl -s -m 60 -H 'Content-Type: application/json' -d "{\"model\":\"keyhole\",\"messages\":[{\"role\":\"user\",\"content\":\"$1\"}],\"max_tokens\":24,\"temperature\":0}" "http://127.0.0.1:$port/v1/chat/completions" | grep -o '"finish_reason":"[a-z_]*"'; }
    for i in $(seq 1 "$tries"); do
        echo "$(now) try $i: $(ask 'Name three colours, one word each.'); idle 3 s, then 1.2 GB in 4 s beside it" | tee -a "$rec"
        sleep 3
        "$T" --log "$log" --wait 0.2 --step-mb 128 --every 0.4 --max-gb 1.21 --seconds 14 --after 4 > "$out/$name.take$i.log" 2>&1
        sleep 6
        now_known=$(reports); new=$(fresh "$known" "$now_known"); known=$now_known
        echo "$(now) try $i: new reports: ${new:-none}" | tee -a "$rec"
        [ -n "$new" ] && break
    done
    echo "$(now) after: $(ask 'Say yes.')" | tee -a "$rec"
    touch "$out/$name.stop"; sleep 2; kill $pid 2>/dev/null; wait $pid 2>/dev/null
    sleep 7
    echo "$(now) after the end: new reports: $(fresh "$known" "$(reports)")" | tee -a "$rec" ;;
ends)
    name=$1 n=$2 budget=$3; shift 3
    model=$MAIN/models/Qwen3.8-Flash-Next-GGUF/Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf
    rec=$out/$name.ends.log start=$SECONDS hits=0 known=$(reports)
    echo "$(now) start" | tee "$rec"
    for i in $(seq 1 "$n"); do
        [ $((SECONDS - start)) -gt $((budget - 30)) ] && { echo "$(now) out of time after $((i - 1)) ends" | tee -a "$rec"; break; }
        log=$out/$name.$i.log stop=$out/$name.$i.stop
        rm -f "$stop"
        KEYHOLE_STOP=$stop KEYHOLE_BUDGET=1 "$E" run "$model" "$WARM" "$C/qwen-ref/code-tokens.bin" --tokens 3000 "$@" > "$log" 2>&1 &
        pid=$!
        until grep -q "^budget at" "$log" 2>/dev/null; do
            sleep 0.2
            kill -0 $pid 2>/dev/null || { echo "end $i: the engine ended before it wrote" | tee -a "$rec"; tail -3 "$log"; exit 1; }
        done
        ms=$((1000 + RANDOM % 2000))
        sleep "$(printf '%d.%03d' $((ms / 1000)) $((ms % 1000)))"
        at=$(now)
        if [ -n "${ASK:-}" ]; then
            touch "$stop"
            for _ in $(seq 30); do kill -0 $pid 2>/dev/null || break; sleep 0.1; done
        fi
        kill $pid 2>/dev/null; wait $pid 2>/dev/null
        gone=$(now)
        sleep 8
        now_known=$(reports); new=$(fresh "$known" "$now_known"); known=$now_known
        echo "end $i: ended at $at, gone at $gone, after $ms ms of writing; new reports: ${new:-none}" | tee -a "$rec"
        [ -n "$new" ] && hits=$((hits + 1))
        [ $hits -ge "${STOP_AT:-2}" ] && { echo "$(now) stopped at report $hits" | tee -a "$rec"; break; }
    done ;;
spares)
    name=$1 model=$2 spares=$3; shift 3
    for s in $spares; do
        log=$out/$name-spare$s.log
        KEYHOLE_SPARE_GB=$s "$E" run "$model" "$WARM" "$C/qwen-engine/code.bin" --tokens 100 --ctx "${CTX:-32768}" --ram-gb 24 "$@" > "$log" 2>&1
        echo "spare $s GB (exit $?): $(grep -m1 'experts in VRAM' "$log")"
        grep -E "VRAM: |tok/s" "$log" | head -4 | sed 's/^/    /'
    done ;;
*) echo "modes: press, idle, ends, spares" >&2; exit 64 ;;
esac
