"""Where a served session's written tokens went, from the engine's log (KEYHOLE_TURNS and KEYHOLE_TIMES set).

    python -I lab/logparts.py LOG [LOG...]
    python -I lab/logparts.py --replies LOG     # also a line a reply: its own passes of four positions

Reads counts and milliseconds only: each request's line ("msg_N: P prompt tokens, K kept, R run in S s ...; W
written in T s"), and the lines the engine prints before the next prompt. Those are of two kinds (qwen4.rs,
`batch`): the picks by tier of the tokens written since the last prompt (KEYHOLE_TURNS: the reply's own), and
the milliseconds by part of all the tokens written since the start (KEYHOLE_TIMES: a running mean). A reply's
own milliseconds are the difference of two running sums (mean times tokens); the means are printed to 0.01 ms,
so a short reply's own figure is rough, and a group of replies' sum is good to about 0.1 ms a token.

Prints, for each log: the session's figures (the last running mean, which is exact), the same by how many
tokens the context held (the request's prompt) and by the session's thirds, every part weighted by the tokens
written. Nothing of what was said is read: the log holds none unless KEYHOLE_TEXT was set, and no line of the
log is printed as it is.

With --replies, a line a reply written with the head: its own passes that checked four positions (the
difference of that line's running sums), the minutes the engine had run requests until its end, the GPU's
milliseconds a pass up to the picks and for the output, the CPU's for the experts that were there, and those
over the reply's share of picks from RAM (ms a pass if every pick were RAM's). That last is a rate of the CPU's
experts apart from how many there were, give or take how often four positions share an expert (they share more
when RAM holds more of the hot ones, which lowers it). Its drift over a session is what to read.
"""
import re
import sys

NUM = r"([0-9.]+)"
REQUEST = re.compile(rf"^msg_(\d+): (\d+) prompt tokens, (\d+) kept, (\d+) run in {NUM} s.*?; (\d+) written in {NUM} s")
TIERS = re.compile(rf"^  the (\d+) tokens written before this prompt: VRAM {NUM}%, RAM {NUM}%, SSD {NUM}% of their picks; {NUM}% stood in for")
GPU = re.compile(rf"^  on the GPU's clock, ms a token: the layers up to their picks {NUM}, their shared and VRAM experts {NUM} .*?idle until the CPU's sums {NUM}, the output {NUM}: {NUM}")
CPU = re.compile(
    rf"^  on the CPU's clock, ms a token: encoding and submitting {NUM}, idle until the picks {NUM} \(the picks of {NUM} of \d+ layers were there first(?:; {NUM} of it putting[^)]*)?\), asking the store {NUM}, the experts that are there {NUM} \({NUM} us a call and {NUM} us an expert\), waiting for reads {NUM}, the experts read, the sum and the event {NUM}, the moves {NUM}")
AROUND = re.compile(
    rf"^  around the layers, ms a token on the CPU's clock: outside the engine {NUM}, the rows {NUM}, the read-ahead {NUM}, to the first submission {NUM}, the layers {NUM}, the moves {NUM}, then until the logits are in RAM {NUM}, copying them out {NUM}: {NUM}")
LOADED = re.compile(r"^loaded in ([0-9.]+) s: (\d+) experts in VRAM")
DRIVE = re.compile(r"^  the drive: ([0-9.]+) GB read .* ([0-9.]+) GB/s")
SHED = re.compile(r"^msg_\d+: shed")
LAP4 = re.compile(
    rf"^  (\d+) passes that checked 4 positions wrote .*?on the GPU's clock the layers up to their picks {NUM}, their shared and VRAM experts {NUM}, idle until the CPU's sums {NUM}, the output {NUM}; on the CPU's, .*?the experts that are there {NUM},")
LAP_KEYS = ["up", "vram", "idle", "out", "there"]

GPU_KEYS = ["gpu_up", "gpu_vram", "gpu_idle", "gpu_out", "gpu_all"]
CPU_KEYS = ["encode", "wait", "late", "leavers", "ask", "there", "us_call", "us_expert", "reads", "rest", "moves"]
AROUND_KEYS = ["outside", "rows", "ahead", "first", "layers", "moves2", "logits", "copy", "all"]
TIMED = GPU_KEYS + CPU_KEYS + AROUND_KEYS
TIER_KEYS = ["vram", "ram", "ssd", "stood"]

# The rows printed, in order: (key, label).
PARTS = [
    ("gpu_up", "GPU: layers up to their picks"), ("gpu_vram", "GPU: shared and VRAM experts"),
    ("gpu_idle", "GPU: idle until the CPU's sums"), ("gpu_out", "GPU: the output"), ("gpu_all", "GPU: a token"),
    ("encode", "CPU: encoding and submitting"), ("wait", "CPU: idle until the picks"), ("leavers", "  of it, the leavers into RAM"),
    ("ask", "CPU: asking the store"), ("there", "CPU: the experts that are there"), ("us_expert", "  us an expert"),
    ("reads", "CPU: waiting for reads"), ("rest", "CPU: experts read, sum, event"), ("moves", "CPU: the moves"),
    ("outside", "CPU: outside the engine"), ("rows", "CPU: the rows"), ("ahead", "CPU: the read-ahead"),
    ("first", "CPU: to the first submission"), ("logits", "CPU: until the logits in RAM"), ("copy", "CPU: copying them out"),
    ("all", "CPU: a token, by its parts"),
    ("vram", "picks from VRAM, %"), ("ram", "picks from RAM, %"), ("ssd", "picks from the SSD, %"), ("stood", "picks stood in for, %"),
]


def read(path):
    """The requests, each a dict of its counts (with the running means after it, `cum`), and the load's lines."""
    rows, load, current = [], {}, None
    for line in open(path, encoding="utf-8", errors="replace"):
        if m := LOADED.match(line):
            load["experts"] = int(m[2])
        elif m := DRIVE.match(line):
            load["drive"] = float(m[2])
        elif SHED.match(line):
            load["sheds"] = load.get("sheds", 0) + 1
        elif m := REQUEST.match(line):
            rows.append(dict(msg=int(m[1]) % 100000, prompt=int(m[2]), kept=int(m[3]), run=int(m[4]), run_s=float(m[5]), written=int(m[6]), written_s=float(m[7])))
            current = rows[-1]
        elif m := TIERS.match(line):
            # The reply's own picks: the latest request that wrote as many tokens.
            r = next((r for r in reversed(rows) if r["written"] == int(m[1]) and "vram" not in r), None)
            if r is not None:
                r.update(zip(TIER_KEYS, map(float, m.groups()[1:])))
        elif current is not None and (m := GPU.match(line)):
            current.setdefault("cum", {}).update(zip(GPU_KEYS, map(float, m.groups())))
        elif current is not None and (m := CPU.match(line)):
            # Logs from before the moves' leavers came back from VRAM have no such part: 0.
            current.setdefault("cum", {}).update(zip(CPU_KEYS, (float(v or 0) for v in m.groups())))
        elif current is not None and (m := AROUND.match(line)):
            current.setdefault("cum", {}).update(zip(AROUND_KEYS, map(float, m.groups())))
        elif current is not None and (m := LAP4.match(line)):
            current["lap4"] = (int(m[1]), dict(zip(LAP_KEYS, map(float, m.groups()[1:]))))
    # Each reply's own sums (ms): the running sum after it less the one before. The running count of tokens is
    # taken as the sum of the tokens written, which is what the engine steps.
    total, before = 0, None
    for r in rows:
        total += r["written"]
        r["upto"] = total
        if "cum" in r and len(r["cum"]) == len(TIMED):
            r["sums"] = {k: r["cum"][k] * total - (before["cum"][k] * before["upto"] if before else 0.0) for k in TIMED}
            before = r
    return rows, load


def group(rows):
    """Weighted figures of a group of replies: timed parts from their own sums, tiers from their own shares."""
    out = {}
    timed = [r for r in rows if "sums" in r]
    n = sum(r["written"] for r in timed)
    for k in TIMED:
        # A fit (us an expert, a call) and a count of layers are not sums: the session's column alone has them.
        out[k] = sum(r["sums"][k] for r in timed) / n if n and k not in ("us_call", "us_expert", "late") else float("nan")
    tiered = [r for r in rows if "vram" in r]
    m = sum(r["written"] for r in tiered)
    for k in TIER_KEYS:
        out[k] = sum(r[k] * r["written"] for r in tiered) / m if m else float("nan")
    return out


def main():
    for path in sys.argv[1:]:
        rows, load = read(path)
        timed = [r for r in rows if "sums" in r]
        last = timed[-1] if timed else None
        print(f"== {path}")
        print(f"  load: {load.get('experts')} experts in VRAM, the drive {load.get('drive')} GB/s; {len(rows)} requests, "
              f"{len(timed)} with their parts ({last['upto'] if last else 0} tokens); sheds {load.get('sheds', 0)}; prompts up to {max(r['prompt'] for r in rows)} tokens")
        # The whole session by its last running means (exact), then groups by their replies' own sums.
        third = last["upto"] / 3 if last else 0
        groups = [("session", rows, last["cum"] if last else {}),
                  ("prompt<16k", [r for r in rows if r["prompt"] < 16384], None),
                  ("16k-32k", [r for r in rows if 16384 <= r["prompt"] < 32768], None),
                  ("32k-48k", [r for r in rows if 32768 <= r["prompt"] < 49152], None),
                  ("48k-100k", [r for r in rows if 49152 <= r["prompt"] < 100000], None),
                  (">=100k", [r for r in rows if r["prompt"] >= 100000], None),
                  ("1st third", [r for r in rows if r["upto"] <= third], None),
                  ("2nd third", [r for r in rows if third < r["upto"] <= 2 * third], None),
                  ("3rd third", [r for r in rows if r["upto"] > 2 * third], None)]
        cols = []
        for name, these, exact in groups:
            g = group(these)
            if exact:
                g.update(exact)
            written, secs = sum(r["written"] for r in these), sum(r["written_s"] for r in these)
            g["timed_tokens"] = sum(r["written"] for r in these if "sums" in r)
            cols.append((name, len(these), written, secs, g))
        w = 12
        print("  ms a written token, weighted by tokens".ljust(40) + "".join(f"{c[0]:>{w}}" for c in cols))
        print("  requests".ljust(40) + "".join(f"{c[1]:>{w}}" for c in cols))
        print("  tokens written".ljust(40) + "".join(f"{c[2]:>{w}}" for c in cols))
        print("  of them with their parts".ljust(40) + "".join(f"{c[4]['timed_tokens']:>{w}}" for c in cols))
        print("  written tok/s (tokens / seconds)".ljust(40) + "".join(f"{(c[2] / c[3] if c[3] else float('nan')):>{w}.2f}" for c in cols))
        print("  ms a token by the request lines".ljust(40) + "".join(f"{(1e3 * c[3] / c[2] if c[2] else float('nan')):>{w}.2f}" for c in cols))
        for key, label in PARTS:
            print(f"  {label}".ljust(40) + "".join(f"{c[4].get(key, float('nan')):>{w}.2f}" for c in cols))
        if replies:
            by_reply(rows)


def by_reply(rows):
    """A line a reply: its own passes of four positions, from the differences of that line's running means."""
    print("  a reply's own passes that checked 4 positions, ms a pass (a reply of a few passes is rough):")
    print(f"  {'msg':>5} {'minutes':>8} {'prompt':>7} {'passes':>7} {'RAM %':>6} {'GPU up':>7} {'output':>7} {'CPU there':>10} {'/ RAM share':>12}")
    minutes, before = 0.0, None
    for r in rows:
        minutes += (r["run_s"] + r["written_s"]) / 60
        if "lap4" not in r or "ram" not in r:
            continue
        n, cum = r["lap4"]
        m, old = before if before else (0, dict.fromkeys(LAP_KEYS, 0.0))
        if n > m:
            own = {k: (cum[k] * n - old[k] * m) / (n - m) for k in LAP_KEYS}
            print(f"  {r['msg']:>5} {minutes:>8.1f} {r['prompt']:>7} {n - m:>7} {r['ram']:>6.1f} {own['up']:>7.2f} {own['out']:>7.2f} {own['there']:>10.2f} {100 * own['there'] / r['ram']:>12.1f}")
        before = (n, cum)


if __name__ == "__main__":
    replies = "--replies" in sys.argv
    sys.argv = [a for a in sys.argv if a != "--replies"]
    main()
