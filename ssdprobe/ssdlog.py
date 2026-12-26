"""What the drive gave the store, from the log store.rs writes when KEYHOLE_SSD_LOG is set.

    python ssdprobe/ssdlog.py LOG.bin [--at SECONDS...]

The log splits at its longest idle gap (the engine's load, then its run) unless --at gives
the times (from the store's opening) to split at. For each part: the drive's rate while it was reading, by how many reads were in
flight; how long it stood idle between the part's first read and its last, and in what gaps; how
long the main thread waited and what the drive did meanwhile; how long a read waited for a free
thread and a report for the main thread; and the rate in each 5 seconds.

A log that says where positions end (store.rs writes them since the log is in records) also gets
the tokens written one at a time, whose end is not one of a batch's: what they waited for (an
expert asked for now, FRONT, or one read ahead that was still on its way), where a wait's time
went, what else the drive was reading meanwhile, and the same reply by reply.
"""
import sys

import numpy as np

MAX = np.iinfo(np.uint64).max
FRONT, HURRIED, WAITED = 1, 2, 4


def load(path):
    """The reads (queued, taken, done, reported, the blocking call that took it, bytes, kind, slot), the waits
    (began, ended, slots, reads to come, moved to the front) and the positions' ends, in seconds."""
    w = np.fromfile(path, dtype="<u8")
    if w[0] == MAX:  # records of eight words: 0 a read, 1 a wait, 2 a position's end
        rec = w[1:1 + (len(w) - 1) // 8 * 8].reshape(-1, 8)
        reads, waits, marks = rec[rec[:, 0] == 0][:, 1:], rec[rec[:, 0] == 1][:, 1:6].astype(np.float64), rec[rec[:, 0] == 2][:, 1] / 1e9
        waits[:, :2] /= 1e9
        kind, slot = (reads[:, 6] & 255).astype(np.int64), (reads[:, 6] >> 8).astype(np.int64)
    else:  # as it was: the counts, the reads, the waits; written only by a store that was dropped
        nr, nw = int(w[0]), int(w[1])
        reads = w[2:2 + 6 * nr].reshape(nr, 6)
        waits = w[2 + 6 * nr:2 + 6 * nr + 2 * nw].reshape(nw, 2).astype(np.float64) / 1e9
        kind, slot, marks = None, None, np.zeros(0)
    called = np.where(reads[:, 4] == MAX, np.nan, reads[:, 4].astype(np.float64) / 1e9)
    q, s, e, r = (reads[:, i].astype(np.float64) / 1e9 for i in range(4))
    return q, s, e, r, called, reads[:, 5].astype(np.float64), waits, kind, slot, marks


def report(name, q, s, e, r, called, b, waits):
    n, m = len(s), len(waits)
    if n == 0:
        return
    rate = b / np.maximum(e - s, 1e-9)
    t = np.concatenate([s, e, waits[:, 0], waits[:, 1]])
    zn, zm = np.zeros(n), np.zeros(m)
    dd = np.concatenate([np.ones(n), -np.ones(n), zm, zm])
    dr = np.concatenate([rate, -rate, zm, zm])
    dw = np.concatenate([zn, zn, np.ones(m), -np.ones(m)])
    o = np.argsort(t, kind="stable")
    t, depth, flow, inwait = t[o], np.cumsum(dd[o])[:-1], np.cumsum(dr[o])[:-1], np.cumsum(dw[o])[:-1]
    dt = np.diff(t)
    busy = dt[depth > 0.5].sum()
    span = e.max() - q.min()
    print(f"{name}: {n} reads, {b.sum() / 1e9:.2f} GB in {span:.1f} s; the drive busy {busy:.2f} s = {b.sum() / busy / 1e9:.2f} GB/s while reading")
    # The drive idle: the pieces of time with no read in flight, between the part's first read and its last.
    inside = (t[:-1] >= s.min()) & (t[1:] <= e.max())
    gaps = np.sort(dt[inside & (depth < 0.5)])[::-1]
    long = gaps[gaps >= 1e-3]
    print(f"  the drive idle {gaps.sum():.2f} s between its first read and its last: {long.sum():.2f} s of it in {len(long)} gaps of 1 ms or more "
          f"(the longest {', '.join(f'{1e3 * g:.0f}' for g in long[:5])} ms)")
    rows = []
    for lo, hi, label in ((1, 1, "1"), (2, 2, "2"), (3, 3, "3"), (4, 7, "4-7"), (8, 99, "8")):
        k = (depth > lo - 0.5) & (depth < hi + 0.5)
        if dt[k].sum() > 0:
            rows.append(f"{label}: {100 * dt[k].sum() / busy:.0f}% at {(dt * flow)[k].sum() / dt[k].sum() / 1e9:.2f}")
    print("  reads in flight, share of the busy time and GB/s: " + ", ".join(rows))
    waited = dt[inwait > 0.5].sum()
    if waited > 0:
        parts = []
        for lo, hi, label in ((0, 0, "idle"), (1, 2, "1-2 reads"), (3, 7, "3-7"), (8, 99, "8")):
            k = (inwait > 0.5) & (depth > lo - 0.5) & (depth < hi + 0.5)
            parts.append(f"{label} {1e3 * dt[k].sum() / max(m, 1):.3f}")
        print(f"  the main thread waited {waited:.2f} s in {m} waits; per wait in ms, the drive: " + ", ".join(parts))
    # A report the main thread was blocked for: from the read's end to the main thread having it.
    k = ~np.isnan(called) & (e >= called)
    if k.any():
        late = np.sort(1e6 * (r[k] - e[k]))
        print(f"  report to a waiting main thread, us: median {late[len(late) // 2]:.0f}, 90th {late[len(late) * 9 // 10]:.0f}, 99th {late[len(late) * 99 // 100]:.0f}; {1e3 * late.sum() / 1e6:.0f} ms in all ({len(late)} reports)")
    # A read queued while a thread was free: from its push to a thread starting it.
    ss, es = np.sort(s), np.sort(e)
    free = (np.searchsorted(ss, q, "right") - np.searchsorted(es, q, "right")) < 8
    if free.any():
        start = np.sort(1e6 * (s[free] - q[free]))
        print(f"  read queued with a thread free, to its start, us: median {start[len(start) // 2]:.0f}, 90th {start[len(start) * 9 // 10]:.0f}, 99th {start[len(start) * 99 // 100]:.0f} ({free.sum()} reads)")
    windows = []
    for w0 in np.arange(q.min(), e.max(), 5.0):
        k = (t[:-1] >= w0) & (t[:-1] < w0 + 5.0)
        on = dt[k & (depth > 0.5)].sum()
        if on > 0.2:
            windows.append(f"{(dt * flow)[k].sum() / on / 1e9:.2f}")
    print("  GB/s while reading, each 5 s: " + " ".join(windows))


def ms(v):
    """Seconds as ms: the mean, the median and the 90th of a hundred."""
    v = np.sort(np.asarray(v, dtype=np.float64))
    return "none" if len(v) == 0 else f"{1e3 * v.mean():.2f} (median {1e3 * v[len(v) // 2]:.2f}, 90th {1e3 * v[len(v) * 9 // 10]:.2f})"


def reads_of_an_expert(slot):
    """3, or 2 where the experts have no gate: every expert that comes into a slot is that many reads into it. An engine
    that was stopped may have ended in the middle of some."""
    counts = np.bincount(slot)
    counts = counts[counts > 0]
    return 3 if len(counts) == 0 or (counts % 3 == 0).mean() >= (counts % 2 == 0).mean() else 2


def written(q, s, e, r, b, waits, kind, slot, marks):
    """The tokens written one at a time: a position whose end is more than 10 ms from the next one's and the last one's
    (a batch's positions end together, but for the first, after which the batch's records are written: a few ms)."""
    n, gap = len(marks), np.diff(marks)
    lone = np.zeros(n, bool)
    if n > 2:
        lone[1:] = gap > 1e-2
        lone[1:-1] &= gap[1:] > 1e-2
    if not lone.any():
        return
    began, ended, per = waits[:, 0], waits[:, 1], reads_of_an_expert(slot)

    def at(t):  # the written token a time is in, or -1: a token is from the position's end before it to its own
        j = np.minimum(np.searchsorted(marks, t, "left"), n - 1)
        return np.where(lone[j] & (t <= marks[j]), j, -1)

    def flying(these):  # how many of these reads are in a thread's hands at a time
        taken, done = np.sort(s[these]), np.sort(e[these])
        return lambda t: np.searchsorted(taken, t, "right") - np.searchsorted(done, t, "right")

    tokens, span = int(lone.sum()), (marks[lone] - marks[np.flatnonzero(lone) - 1]).sum()
    reply = np.cumsum(lone & ~np.concatenate([[False], lone[:-1]])) - 1  # of a written token: its reply, in order
    behind = kind & (FRONT | HURRIED) == 0  # read ahead and never moved to the front
    depth, behind_flying, qs, ss = flying(np.ones(len(s), bool)), flying(behind), np.sort(q), np.sort(s)
    # Each wait: the reads reported in it into the slots it was for, when the last of them was taken and done.
    of = np.searchsorted(began, r, "right") - 1
    k = np.flatnonzero((kind & WAITED > 0) & (of >= 0))
    asked, taken, done = np.zeros(len(waits), bool), np.full(len(waits), -np.inf), np.full(len(waits), -np.inf)
    asked[of[k][kind[k] & FRONT > 0]] = True
    np.maximum.at(taken, of[k], s[k])
    np.maximum.at(done, of[k], e[k])
    parts = np.stack([np.clip(taken - began, 0, None), np.clip(done - np.maximum(taken, began), 0, None), ended - np.maximum(done, began)], axis=1)
    wt, rt = at(began), at(q)
    # The drive while such tokens are written: a piece of time between two events is theirs if its middle is.
    t = np.concatenate([s, e, marks])
    o = np.argsort(t, kind="stable")
    t, level = t[o], np.cumsum(np.concatenate([np.ones(len(s)), -np.ones(len(e)), np.zeros(n)])[o])[:-1]
    dt = np.diff(t)
    theirs = at(t[:-1] + dt / 2)

    def drive(k):
        return [dt[k & (level > lo - 0.5) & (level < hi + 0.5)].sum() for lo, hi in ((1, 99), (0, 0), (1, 2), (3, 5), (6, 99))]

    busy, *shares = drive(theirs >= 0)
    w, rw = wt >= 0, rt >= 0
    print(f"written one at a time: {tokens} tokens, {1e3 * span / tokens:.2f} ms a token; the drive busy {100 * busy / span:.0f}% of that, at {b[rw].sum() / busy / 1e9:.2f} GB/s; "
          f"reads in flight, share of the time: " + ", ".join(f"{label} {100 * v / span:.0f}%" for label, v in zip(("none", "1-2", "3-5", "6-8"), shares)))
    front, hurried, late = rw & (kind & FRONT > 0), rw & (kind & HURRIED > 0), rw & (kind & (FRONT | HURRIED | WAITED) == WAITED)
    print(f"  experts a token: {front.sum() / per / tokens:.2f} asked for now, {(rw & (kind & FRONT == 0)).sum() / per / tokens:.1f} read ahead "
          f"({hurried.sum() / per / tokens:.2f} of them moved to the front when a token waited for them, {late.sum() / per / tokens:.2f} waited for in a thread's hands); {b[rw].sum() / tokens / 1e6:.0f} MB a token")
    print(f"  waits a token: {w.sum() / tokens:.2f}, {1e3 * (ended - began)[w].sum() / tokens:.2f} ms; each for {waits[w, 2].mean():.2f} experts")
    for label, sel in (("for an expert asked for now", w & asked), ("for experts on their way only", w & ~asked)):
        if sel.any():
            a, d, c = 1e3 * parts[sel].mean(axis=0)
            print(f"  a wait {label}: {sel.sum() / tokens:.2f} a token, {1e3 * (ended - began)[sel].sum() / tokens:.2f} ms a token; ms a wait {ms((ended - began)[sel])}: "
                  f"until the last of its reads had a thread {a:.2f}, that read in the drive {d:.2f}, its report {c:.2f}")
    for label, sel in (("asked for now", front), ("moved to the front", hurried), ("read ahead", rw & behind)):
        if sel.any():
            print(f"  a read {label}, ms: queued to taken {ms((s - q)[sel])}, taken to done {ms((e - s)[sel])}")
    if front.any():
        # What an expert asked for now finds: the threads and the line a moment before it is queued, and what flies beside it once taken.
        before, beside = q[front] - 1e-6, behind_flying(s[front])
        busy_threads, line = depth(before), np.searchsorted(qs, before, "right") - np.searchsorted(ss, before, "right")
        print(f"  when a read is asked for now: {busy_threads.mean():.1f} threads at work (all 8 in {100 * (busy_threads >= 8).mean():.0f}%), {line.mean():.1f} reads in the line before it; "
              f"when it is taken: {beside.mean():.1f} reads read ahead in flight beside it")
        rows = [f"{label}: {100 * sel.mean():.0f}%, {1e3 * (e - s)[front][sel].mean():.2f}" for label, sel in
                (("none", beside == 0), ("1-2", (beside > 0) & (beside < 3)), ("3-5", (beside > 2) & (beside < 6)), ("6-8", beside > 5)) if sel.any()]
        print("    by those beside it, share and ms from taken to done: " + ", ".join(rows))
    print("  by reply: tokens; ms a token; waits a token for an expert asked for now, ms each; for experts on their way only, ms each; ms waited a token; experts read ahead a token; the drive busy")
    for i in range(reply[lone].max() + 1):
        mine = lone & (reply == i)
        count, seconds = mine.sum(), (marks[mine] - marks[np.flatnonzero(mine) - 1]).sum()
        wi, ri = w & mine[np.maximum(wt, 0)], rw & mine[np.maximum(rt, 0)]
        each = lambda sel: f"{sel.sum() / count:.2f}, {1e3 * (ended - began)[sel].mean() if sel.any() else 0:.2f}"
        print(f"    {i + 1}: {count}; {1e3 * seconds / count:.2f}; {each(wi & asked)}; {each(wi & ~asked)}; {1e3 * (ended - began)[wi].sum() / count:.2f}; "
              f"{(ri & (kind & FRONT == 0)).sum() / per / count:.1f}; {100 * drive((theirs >= 0) & mine[np.maximum(theirs, 0)])[0] / seconds:.0f}%")


def main():
    q, s, e, r, called, b, waits, kind, slot, marks = load(sys.argv[1])
    if kind is not None:
        written(q, s, e, r, b, waits, kind, slot, marks)
    if "--at" in sys.argv:
        cuts = [float(v) for v in sys.argv[sys.argv.index("--at") + 1:]]
    else:
        o = np.argsort(s)
        ends = np.maximum.accumulate(e[o])
        gaps = s[o][1:] - ends[:-1]
        i = int(np.argmax(gaps))
        cuts = [s[o][i + 1]]
        print(f"longest idle gap: {1e3 * gaps[i]:.0f} ms, ending at {cuts[0]:.2f} s; {i + 1} reads before it")
    bounds = [-np.inf] + cuts + [np.inf]
    for lo, hi in zip(bounds, bounds[1:]):
        k, kw = (q >= lo) & (q < hi), (waits[:, 0] >= lo) & (waits[:, 0] < hi)
        report(f"from {max(lo, 0):.1f} to {min(hi, e.max()):.1f} s", q[k], s[k], e[k], r[k], called[k], b[k], waits[kw])


if __name__ == "__main__":
    main()
