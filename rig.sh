#!/usr/bin/env bash
# The rig takes one job at a time: one GPU, one SSD, 32 GB of RAM, 16 CPU threads.
# A build or a run beside a measurement makes the measurement wrong, and two engines do
# not fit in memory.
#
#   bash rig.sh WHO SECONDS COMMAND [ARGS...]      # from the repository's root, or a worktree's with "$MAIN/rig.sh"
#
# Waits its turn (first come, first served; up to 4 minutes), runs COMMAND for at most
# SECONDS (180 at most; an engine is asked to stop then, and what still runs 3 s later is
# ended), then frees the rig. Everything that compiles, uses the GPU, reads
# the model files or runs many CPU threads goes through this. The lock and the queue are in
# .git, which every worktree of the repository shares; in a tree without .git (a download) they
# are in results/cache beside this script, as chat.sh has them.
#
# WHO is your name, the same every time: it is your place in the queue. If the wait runs
# out (exit status 75), run the command again within 3 minutes and you keep your place.
#
# A run that cannot be split (a model that takes minutes to load, a reply longer than a job)
# may take up to 2,400 seconds with KEYHOLE_RIG_LONG=1 in its environment. Everyone else waits
# that long, so it is for hours when nothing else needs the rig; its lock is kept fresh meanwhile.
#
# Give the calling tool its longest timeout (10 minutes), so that this script is never
# killed while it waits or holds the lock.
set -u
who=${1//[^A-Za-z0-9_-]/_}
limit=$2
shift 2
most=180
[ -n "${KEYHOLE_RIG_LONG:-}" ] && most=2400
if [ "$limit" -gt "$most" ]; then
    echo "rig: a job gets at most $most seconds; split it" >&2
    exit 64
fi
shared="$(git -C "$(dirname "$0")" rev-parse --path-format=absolute --git-common-dir 2>/dev/null)"
[ -n "$shared" ] || { shared="$(cd "$(dirname "$0")" && pwd)/results/cache"; mkdir -p "$shared"; }
lock="$shared/rig.lock"
queue="$shared/rig.queue"
mkdir -p "$queue"
# A ticket's name sorts by when its owner first asked. Only the oldest ticket may take the rig.
ticket=$(ls "$queue" | grep -m 1 "\.$who\$")
ticket="$queue/${ticket:-$(date +%s%N).$who}"
give_up=$((SECONDS + 240))
while :; do
    touch "$ticket"
    # A ticket nobody has touched for 3 minutes belongs to a waiter that is gone.
    find "$queue" -type f -mmin +3 -delete 2>/dev/null
    if [ "$queue/$(ls "$queue" | head -n 1)" = "$ticket" ] && mkdir "$lock" 2>/dev/null; then
        break
    elif [ -n "$(find "$lock" -maxdepth 0 -mmin +12 2>/dev/null)" ]; then
        # A job runs 3 minutes at most and a long one keeps its lock fresh: this lock's holder died without freeing it.
        echo "rig: clearing a lock left behind by: $(cat "$lock/who" 2>/dev/null)" >&2
        rm -rf "$lock"
    elif [ "$SECONDS" -ge "$give_up" ]; then
        echo "rig: waited 4 minutes, held by: $(cat "$lock/who" 2>/dev/null). Run this again to keep your place." >&2
        exit 75
    else
        sleep 0.3
    fi
done
rm -f "$ticket"
trap 'rm -rf "$lock"' EXIT
line="$who, since $(date +%H:%M:%S): $*"
echo "$line" > "$lock/who"
# The job's engines stop by themselves, leaving the GPU nothing to wait on, once $lock/stop is there
# (KEYHOLE_STOP, engine/src/gpu.rs): at the limit that file comes first, and what still runs 3 s later
# is ended hard. An engine ended in the middle of a GPU submission often leaves Windows to reset the
# GPU (results/placement.md). Status 124 says that the limit was reached, as before. The file is
# made only while the lock is still this job's, never in a later job's. A script that gives its
# engines a KEYHOLE_STOP of its own ends them itself before the limit (lab/vram.sh does).
# The job runs in the background, where Ctrl+C does not reach it: Ctrl+C or a TERM to this script
# asks it to stop the same way, and the lock goes only once the job has ended.
export KEYHOLE_STOP="$lock/stop"
exec 3<&0
timeout -k 10 $((limit + 3)) "$@" <&3 3<&- &
job=$!
# (Their output goes nowhere: a `sleep` that outlives this script must not hold the caller's pipe open until the limit.)
( sleep "$limit"; [ "$(cat "$lock/who" 2>/dev/null)" = "$line" ] && touch "$KEYHOLE_STOP" ) 3<&- > /dev/null 2>&1 &
asker=$!
keeper=
if [ "$limit" -gt 180 ]; then # a long job: a waiter clears a lock nobody has touched for 12 minutes
    ( while sleep 30 && kill -0 $$ 2>/dev/null; do touch -c "$lock"; done ) 3<&- > /dev/null 2>&1 &
    keeper=$!
fi
end_job() {
    touch "$KEYHOLE_STOP"
    for _ in $(seq 30); do kill -0 $job 2>/dev/null || break; sleep 0.1; done
    kill $job $asker $keeper 2>/dev/null
    wait $job 2>/dev/null
}
trap 'end_job; exit 130' INT
trap 'end_job; exit 143' TERM
wait $job
status=$?
kill $asker $keeper 2>/dev/null
[ -e "$KEYHOLE_STOP" ] && status=124
exit $status
