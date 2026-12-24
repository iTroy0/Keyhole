"""A served session's reads, request by request, from the engine's log (KEYHOLE_TURNS and KEYHOLE_TIMES set).

    python -I lab/logreads.py LOG [LOG...]
    python -I lab/logreads.py --sizes LOG [LOG...]   # the reads by size instead, and a straight line through them

For each request: the tokens its read ran and the read's seconds (its line "msg_N: P prompt tokens, K kept, R run
in S s"), the seconds of the read's pairs of pieces (their lines "the pair: ... ms a layer, T s"; a whole piece
prints no such line, so a read of more than a pair's tokens counts only its pair), and the lines the engine
printed inside the read, from its line "now msg_N: reading" to its own line: the account of the reply before,
which a server prints before each prompt's read after the first, comes first in them. Of those, the lines of a
draft step ("    step ..."), which builds before the server's account went reply by reply printed for every step
since the load (`results/clients.md`, "A served session's account of its runs"). Counts and seconds only:
nothing of what was said is read.

With --sizes, for each log the reads after the first by how they go through the model (up to 8 tokens a step's
way, 9 to 31 a piece alone, 32 to 2,048 a pair of pieces or of a piece's halves, more in several calls), the
seconds a read less its one pair where it had one (what a read costs outside its layers), the wait for the n-gram
layer's rows as a share of the reading ("waited for the n-gram layer's rows N ms"), and least-squares lines
seconds = a + b * tokens through the reads of up to 512 and of up to 2,048 tokens: a is what a read would cost
with no token at all, if the cost were a straight line (`results/reading.md`, "What a served request costs outside
its read and its reply"). Where the log has them (KEYHOLE_TIMES, from that section's build on), also the sums of
each request's parts ("msg_N: the request's parts, ms: ...") and of its read's ("the read's parts, ms: ...").
"""
import re
import sys

READING = re.compile(r"^now msg_(\d+): reading")
REQUEST = re.compile(r"^msg_(\d+): (\d+) prompt tokens, (\d+) kept, (\d+) run in ([\d.]+) s")
PAIR = re.compile(r"^  the pair: [\d.]+ ms a layer, ([\d.]+) s")
ROWS = re.compile(r"^  waited for the n-gram layer's rows ([\d.]+) ms")
NUM = r"([\d.]+|-)"
PARTS = re.compile(rf"^msg_\d+: the request's parts, ms: the server waiting for it {NUM}, its body read {NUM}, to its stream's first event {NUM}, then to its read {NUM}, the read {NUM}, the reply {NUM}, after its last token {NUM}")
PARTS_NAMES = ["the server waiting", "its body read", "to its stream's first event", "then to its read", "the read", "the reply", "after its last token"]
READ_PARTS = re.compile(r"^  the read's parts, ms: before its pieces ([\d.]+) \(of it the account of the reply before ([\d.]+)\), its pieces ([\d.]+), the head's runs ([\d.]+), after them ([\d.]+)")
READ_NAMES = ["before its pieces", "of it the account", "its pieces", "the head's runs", "after them"]
SIZES = [("up to 8 (a step's way)", 1, 8), ("9 to 31 (a piece alone)", 9, 31), ("32 to 2,048 (a pair)", 32, 2048), ("more", 2049, 10**12)]


def line_through(points):
    """a and b of the least-squares line y = a + b x through (x, y) points."""
    n = len(points)
    if n < 2:
        return float("nan"), float("nan")
    mx, my = sum(x for x, _ in points) / n, sum(y for _, y in points) / n
    sxx = sum((x - mx) ** 2 for x, _ in points)
    b = sum((x - mx) * (y - my) for x, y in points) / sxx if sxx else float("nan")
    return my - b * mx, b


def read_log(path):
    rows, current, lines, steps, pairs, rows_wait, total, all_steps = [], None, 0, 0, [], 0.0, 0, 0
    parts, read_parts = [0.0] * len(PARTS_NAMES), [0.0] * len(READ_NAMES)
    for raw in open(path, "rb"):
        line = raw.decode("utf-8", "replace").rstrip("\r\n")
        step = line.startswith("    step ")
        total, all_steps = total + 1, all_steps + step
        if m := PARTS.match(line):
            parts = [p + (float(v) if v != "-" else 0.0) for p, v in zip(parts, m.groups())]
        if m := READ_PARTS.match(line):
            read_parts = [p + float(v) for p, v in zip(read_parts, m.groups())]
        if current is None:
            if m := READING.match(line):
                current, lines, steps, pairs, rows_wait = int(m[1]), 0, 0, [], 0.0
            continue
        lines, steps = lines + 1, steps + step
        if m := PAIR.match(line):
            pairs.append(float(m[1]))
        if m := ROWS.match(line):
            rows_wait += float(m[1]) / 1e3
        if (m := REQUEST.match(line)) and int(m[1]) == current:
            rows.append((current, int(m[2]), int(m[4]), float(m[5]), pairs, lines, steps, rows_wait))
            current = None
    return rows, total, all_steps, parts, read_parts


def sizes(path):
    rows, _, _, parts, read_parts = read_log(path)
    reads = [r for r in rows if r[0] > 1]  # the first request's read is the system text's and the tools' too
    reading = sum(r[3] for r in reads)
    print(f"== {path}: {len(reads)} reads after the first, {sum(r[2] for r in reads)} tokens in {reading:.1f} s; "
          f"the n-gram layer's rows waited for {sum(r[7] for r in reads):.2f} s ({100 * sum(r[7] for r in reads) / max(reading, 1e-9):.1f}% of it)")
    for name, lo, hi in SIZES:
        some = [r for r in reads if lo <= r[2] <= hi]
        if some:
            tokens, secs = sum(r[2] for r in some), sum(r[3] for r in some)
            print(f"  {name:24} {len(some):5} reads, {tokens / len(some):7.0f} tokens and {secs / len(some):6.3f} s a read, {tokens / secs:7.1f} tok/s")
    outside = sorted(r[3] - r[4][0] for r in reads if len(r[4]) == 1)
    if outside:
        print(f"  a read less its one pair ({len(outside)} reads): median {outside[len(outside) // 2]:.3f} s, mean {sum(outside) / len(outside):.3f}, most {outside[-1]:.3f}")
    for most in (512, 2048):
        a, b = line_through([(r[2], r[3]) for r in reads if r[2] <= most])
        print(f"  reads of up to {most:,} tokens: s = {a:.3f} + {1e3 * b:.3f} ms a token")
    if any(parts):
        print("  the requests' parts, ms in all: " + ", ".join(f"{n} {v:.1f}" for n, v in zip(PARTS_NAMES, parts)))
    if any(read_parts):
        print("  the reads' parts, ms in all: " + ", ".join(f"{n} {v:.1f}" for n, v in zip(READ_NAMES, read_parts)))


def main():
    args = sys.argv[1:]
    if args and args[0] == "--sizes":
        for path in args[1:]:
            sizes(path)
        return
    for path in args:
        rows, total, all_steps, _, _ = read_log(path)
        print(f"== {path}: {total} lines, {all_steps} of them draft steps")
        print("    msg  prompt tokens   run  read s  its pairs' s  the rest s  lines in the read  of them draft steps")
        for n, prompt, run, secs, pairs, ls, st, _ in rows:
            pair_s = sum(pairs)
            print(f"  {n:>5} {prompt:>14} {run:>5} {secs:>7.2f} {pair_s:>13.2f} {secs - pair_s:>11.2f} {ls:>18} {st:>20}")


if __name__ == "__main__":
    main()
