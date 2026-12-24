"""What a session's context was made of, from the server's log alone (counts and seconds; a log holds no text).

    python lab/session_log.py LOG              totals, and the shares of the context at the end
    python lab/session_log.py LOG --table      a line for every request as well
    python lab/session_log.py LOG --shed       what the same requests would have held and cost had the client
                                               taken stale parts out of the history (below)
    python lab/session_log.py LOG --rules      the same requests under rules of shedding, each scored against the
                                               launcher's (below)

A request's line in the log gives its prompt, how much of it the engine kept from the context it held, what it
ran and what it wrote; the line after says how many of the written tokens were thinking, answer and call. What
a prompt ran beyond the one before it is the results of the calls, with the template's tokens around them. A reply
whose calls were anything but the template's own form has a line of counts too (`call markup:`, server.rs `markup`):
the totals add them up.

--shed is arithmetic on those numbers, not a run. A step is one request: its thinking, its answer, its call and
the result that came back. Shed, a step keeps its answer and its call; its thinking goes; a call of more than
600 tokens (a file's text, in these sessions) keeps 90; a result keeps 150 at most. The engine keeps a prompt's
unchanged start and reads the rest again at READ tokens a second, so a shed costs what follows the first step
it changed: those steps in their short form and the last KEEP steps whole. Writing is timed by the speed these
requests had at the context they held. It says nothing of what the model would have done differently.

Its second table is the same arithmetic by the rules `engine serve --shed MARK --shed-whole K` has (server.rs), in
tokens where the server counts characters: a step's thinking goes but for the template's 3 tokens; a call of more
than 200 tokens (a string of more than 400 characters among its arguments) keeps 100; a result of more than 300
tokens (800 characters) keeps 200. The scripted run of lab/shed.py measured 197 tokens a short step where a step
was 651. A shed comes when the prompt holds MARK or more and a quarter of MARK more than the last shed left. What
a shed reads again follows the engine's checkpoints (qwen4.rs `keep`, `leaves`: one where every piece of a prompt
ends, one every 1,024 written positions, eight at most), with the one the server keeps at its edge and without it
("before it": what the sheds then read that lies before their edge). The last column is the first request whose
prompt leaves less than a quarter of the context for the reply: there a client asks for less or summarises. A step
that came back to a request the server shed is the shed's own count (its line of record: the prompt before the shed,
less what the context held).

--rules is the same kind of arithmetic, made to choose a rule: the log's steps (a reply and the results that came
back to it, as above) under the server's rules with the checkpoint at the edge, so that a shed reads again exactly
what follows its old edge (from where the system text and the tools end, the first time). A short step keeps its
answer, 130 tokens of its call at most and 360 of its results: fitted on the nine sheds of a session of 149 requests
in the app, whose log says what each shed put away (the prompt before and after it); for a log with sheds the check
is printed, shed by shed. A shed's seconds are its tokens at the log's own rate of reading again (READ if it has no
shed); writing is charged by the prompt's size, in milliseconds a token on the line through the log's bands below
(the replies of 300 tokens or more), extended past them. Each rule is scored against the one the launcher gives for
the log's context (code.sh: three eighths of 131,072 and four steps whole, half of a smaller one and two): "both" is
its reading again and its writing. It assumes that the model takes the same steps under every rule.
"""
import re
import sys

READ = 120.0  # tokens a second read again: 2,048 tokens in 16.6 s at a context of 115,000 (results/clients.md)
REQUEST = re.compile(r"^msg_(\d+): (\d+) prompt tokens, (\d+) kept, (\d+) run in ([\d.]+) s = [\d.]+ tok/s; (\d+) written in ([\d.]+) s")
KINDS = re.compile(r"^  msg_(\d+): the most likely token was the one written at (\d+) of (\d+) tokens of thinking, (\d+) of (\d+) of answers, (\d+) of (\d+) of calls")
PICKS = re.compile(r"^  the (\d+) tokens written before this prompt: VRAM ([\d.]+)%, RAM ([\d.]+)%, SSD ([\d.]+)% of their picks; ([\d.]+)% stood in for")
MARKUP = re.compile(r"^  msg_(\d+): call markup: (.*)$")  # counts of what a reply's calls came to (server.rs, `markup`)
SHED = re.compile(r"^msg_(\d+): shed (\d+) steps of the history: the prompt (\d+) tokens to (\d+); it leaves the context at token (\d+), and (\d+) are read again from token (\d+) in ([\d.]+) s")
START = re.compile(r"^msg_\d+: the system text and the tools end at token (\d+)")
SERVING = re.compile(r"^serving .* a context of (\d+) tokens")
BANDS = ((0, 30000), (30000, 60000), (60000, 90000), (90000, 1 << 30))
CALL, RESULT = 130, 360  # what a short step keeps of its call and of its results, at most (--rules; the docstring)


def markup(text):
    """A call markup line's counts by what they count; those of the shapes read as calls begin with "read as calls: "."""
    counts, group = {}, ""
    for part in text.split("; "):
        if part.startswith("read as calls: "):
            group, part = "read as calls: ", part[len("read as calls: "):]
        for item in part.split(", "):
            what, n = item.rsplit(" ", 1)
            counts[group + what] = int(n)
    return counts


def read(path):
    rows, picks, sheds = {}, [], {}
    for line in open(path, encoding="utf-8", errors="replace"):
        if m := REQUEST.match(line):
            rows[int(m[1])] = dict(n=int(m[1]) % 100000, prompt=int(m[2]), kept=int(m[3]), run=int(m[4]), run_s=float(m[5]), written=int(m[6]), write_s=float(m[7]), think=0, answer=0, call=0, top=(0, 0, 0), markup={})
        elif (m := KINDS.match(line)) and int(m[1]) in rows:
            rows[int(m[1])].update(think=int(m[3]), answer=int(m[5]), call=int(m[7]), top=(int(m[2]), int(m[4]), int(m[6])))
        elif (m := MARKUP.match(line)) and int(m[1]) in rows:
            rows[int(m[1])]["markup"] = markup(m[2].rstrip())
        elif m := SHED.match(line):  # before the request's own line: kept until it comes
            sheds[int(m[1])] = dict(steps=int(m[2]), before=int(m[3]), after=int(m[4]), again=int(m[6]), seconds=float(m[8]))
        elif m := PICKS.match(line):
            picks.append((int(m[1]), float(m[2]), float(m[3]), float(m[4]), float(m[5])))
    rows = [rows[n] for n in sorted(rows)]
    for r, p in zip(rows, picks):  # the n-th such line is about what request n wrote
        r["picks"] = p
    for r in rows:
        r["shed"] = sheds.get(r["n"])
    return rows


def totals(rows):
    total = lambda key: sum(r[key] for r in rows)
    end = rows[-1]["prompt"] + rows[-1]["written"]
    results = total("run") - rows[0]["run"]
    print(f"{len(rows)} requests; the first prompt {rows[0]['prompt']} tokens, the context after the last {end}")
    print(f"written {total('written')} in {total('write_s'):.0f} s = {total('written') / total('write_s'):.1f} tok/s: thinking {total('think')}, answers {total('answer')}, calls {total('call')}; read {total('run')} in {total('run_s'):.0f} s")
    share = lambda tokens: f"{tokens} ({100 * tokens / end:.1f}%)"
    print(f"of the context at the end: the first prompt {share(rows[0]['prompt'])}, thinking {share(total('think'))}, answers {share(total('answer'))}, calls {share(total('call'))}, results {share(results)}")
    top = [sum(r["top"][k] for r in rows) for k in range(3)]
    print(f"the most likely token was the one written: thinking {100 * top[0] / max(1, total('think')):.1f}%, calls {100 * top[2] / max(1, total('call')):.1f}%")
    counts = {}
    for r in rows:
        for what, n in r["markup"].items():
            counts[what] = counts.get(what, 0) + n
    marked = sum(1 for r in rows if r["markup"])
    lost = ", ".join(f"{what} {n}" for what, n in counts.items() if not what.startswith("read as calls: "))
    read = ", ".join(f"{what[len('read as calls: '):]} {n}" for what, n in counts.items() if what.startswith("read as calls: "))
    parts = [p for p in (lost, read and "read as calls: " + read) if p]
    print(f"call markup in {marked} of {len(rows)} replies" + (": " + "; ".join(parts) if parts else ""))
    print("by the context held:")
    for low, high in BANDS:
        band = [r for r in rows if low <= r["prompt"] < high]
        long = [r for r in band if r["written"] >= 300]
        seen = [r for r in band if "picks" in r]
        if not band:
            continue
        weight = sum(r["picks"][0] for r in seen) or 1
        mean = lambda k: sum(r["picks"][0] * r["picks"][k] for r in seen) / weight
        speed = f"{sum(r['written'] for r in long) / sum(r['write_s'] for r in long):.1f} tok/s over {len(long)} replies of 300 tokens or more" if long else "no reply of 300 tokens"
        print(f"  {low:>6} to {min(high, end):>6}: {speed}; picks from VRAM {mean(1):.1f}%, RAM {mean(2):.1f}%, the SSD {mean(3):.2f}%; stood in for {mean(4):.1f}%")


def table(rows):
    print("request  prompt   kept    run  written  thinking  answer   call      s")
    for r in rows:
        print(f"{r['n']:>7} {r['prompt']:>7} {r['kept']:>6} {r['run']:>6} {r['written']:>8} {r['think']:>9} {r['answer']:>7} {r['call']:>6} {r['run_s'] + r['write_s']:>6.0f}")


def pace(rows):
    """The speed of writing against the context held, from this log's own replies; and the log's steps."""
    points = []
    for low, high in BANDS:
        long = [r for r in rows if low <= r["prompt"] < high and r["written"] >= 300]
        if long:
            points.append((sum(r["prompt"] for r in long) / len(long), sum(r["written"] for r in long) / sum(r["write_s"] for r in long)))

    def speed(held):
        if held <= points[0][0]:
            return points[0][1]
        for (a, x), (b, y) in zip(points, points[1:]):
            if held <= b:
                return x + (y - x) * (held - a) / (b - a)
        return points[-1][1]

    steps = [dict(think=r["think"], answer=r["answer"], call=r["call"], result=came(rows, i)) for i, r in enumerate(rows)]
    return speed, steps


def came(rows, i):
    """The tokens that came back to request i's reply, as the next prompt holds them: what it ran beyond the context,
    or, where the server shed that prompt, the prompt before the shed less the context (it ran the shed one)."""
    if i + 1 == len(rows):
        return 0
    nxt = rows[i + 1]
    return nxt["shed"]["before"] - rows[i]["prompt"] - rows[i]["written"] if nxt["shed"] else nxt["run"]


def leaves(at, stays):
    """Which checkpoint leaves when there is one too many (qwen4.rs `leaves`): never the last, nor the one at `stays`."""
    before = lambda i: at[i - 1] if i else 0
    score = lambda i: (at[i + 1] - before(i)) / (at[-1] - before(i))
    return min((i for i in range(len(at) - 1) if at[i] != stays), key=score)


def plan(rows, context, mark, keep, pin=True):
    """The log's requests under `engine serve --ctx CONTEXT --shed MARK --shed-whole KEEP` (the docstring's second
    table), with the checkpoint the server keeps at its edge or without: the context's peak, the largest prompt,
    the prompt the last shed left, the sheds, the tokens they read and how many of those lie before the edge, the
    seconds of writing, and the first request whose prompt leaves no quarter of the context for the reply (there a
    client asks for less or summarises; None if there is none)."""
    speed, steps = pace(rows)
    whole = lambda s: s["think"] + s["answer"] + s["call"] + s["result"]
    short = lambda s: s["answer"] + 3 + (100 if s["call"] > 200 else s["call"]) + (200 if s["result"] > 300 else s["result"])
    first = rows[0]["prompt"]
    sizes, edge, floor, at, stays = [], 0, 0, [], None  # the steps so far as the prompt has them; the checkpoints
    sheds, again, before, seconds, peak, largest, held, full = 0, 0, 0, 0.0, 0, 0, 0, None

    def checkpoint(pos):
        if not at or pos > at[-1]:
            at.append(pos)
            if len(at) > 8:
                del at[leaves(at, stays)]

    for n, s in enumerate(steps):
        prompt, start, cut = first + sum(sizes), held, None
        freed = sum(sizes[i] - min(sizes[i], short(steps[i])) for i in range(edge, max(edge, n - keep)))
        if prompt >= max(mark, floor + mark // 4) and n > edge + keep and freed >= mark // 8:  # not for little
            old = first + sum(sizes[:edge])  # where the prompt leaves the context: its old edge
            for i in range(edge, n - keep):
                sizes[i] = min(sizes[i], short(steps[i]))
            edge = n - keep
            prompt = floor = first + sum(sizes)
            while at and at[-1] > old:
                at.pop()
            stays = stays if stays is not None and stays <= old else None
            start = at[-1] if at else 0
            sheds, again, before = sheds + 1, again + prompt - start, before + old - start
            cut = first + sum(sizes[:edge]) if pin else None
        pos = start
        while pos < prompt:  # a prompt is read a piece of 1,024 at a time, one ending at the edge the server keeps
            pos = min(pos + 1024, prompt) if cut is None or not pos < cut < pos + 1024 else cut
            checkpoint(pos)
            stays = pos if pos == cut else stays
        written = s["think"] + s["answer"] + s["call"]
        seconds += written / speed(prompt)
        for pos in range(at[-1] + 1024, prompt + written + 1, 1024):
            checkpoint(pos)
        held = prompt + written
        peak, largest = max(peak, held), max(largest, prompt)
        full = n + 1 if full is None and prompt + context // 4 > context else full
        sizes.append(whole(s))
    return dict(peak=peak, largest=largest, floor=floor, sheds=sheds, again=again, before=before, seconds=seconds, full=full)


def served(rows):
    print("as engine serve --shed MARK --shed-whole K sheds (the docstring says how it is counted):")
    print("context    mark  K     peak  largest prompt  after the last shed  sheds  read at the sheds  without the edge's checkpoint  writing    both  no room for a reply from")
    for context, mark, keep in ((131072, 0, 0), (131072, 48000, 4), (131072, 49152, 4), (131072, 49152, 2), (65536, 24576, 4), (65536, 32768, 2), (32768, 0, 0), (32768, 12288, 4), (32768, 12288, 2), (32768, 16384, 2)):
        p, bare = plan(rows, context, mark or 1 << 60, keep), plan(rows, context, mark or 1 << 60, keep, False)
        full = f"request {p['full']}" if p["full"] else "never"
        if not mark:
            print(f"{context:>7} {'never':>7} {'':>2} {p['peak']:>8} {p['largest']:>15} {'':>20} {0:>6} {'':>18} {'':>30} {p['seconds']:>6.0f} s {p['seconds']:>5.0f} s  {full}")
            continue
        print(f"{context:>7} {mark:>7} {keep:>2} {p['peak']:>8} {p['largest']:>15} {p['floor']:>20} {p['sheds']:>6} {p['again']:>9} = {p['again'] / READ:>4.0f} s"
              f" {bare['again']:>9} = {bare['again'] / READ:>4.0f} s ({bare['before']} before it) {p['seconds']:>6.0f} s {p['seconds'] + p['again'] / READ:>5.0f} s  {full}")


def launcher(context):
    """The mark and the steps left whole that code.sh gives Qwen3.8-Flash-Next at this context."""
    return (context * 3 // 8, 4) if context >= 131072 else (context // 2, 2)


def charge(rows):
    """Milliseconds a written token by the prompt it follows: through the log's bands (the replies of 300 tokens or
    more in each: their mean prompt, their milliseconds a token), on a line from one to the next and on past the
    first and the last."""
    points = []
    for low, high in BANDS:
        long = [r for r in rows if low <= r["prompt"] < high and r["written"] >= 300]
        if long:
            points.append((sum(r["prompt"] for r in long) / len(long), 1000 * sum(r["write_s"] for r in long) / sum(r["written"] for r in long)))

    def ms(held):
        if len(points) == 1:
            return points[0][1]
        for (a, x), (b, y) in zip(points, points[1:]):
            if held <= b or b == points[-1][0]:
                return x + (y - x) * (held - a) / (b - a)
    return ms


def forms(steps):
    """Each step's tokens whole and short (the docstring's --rules), and their running sums from the first step."""
    whole = [s["think"] + s["answer"] + s["call"] + s["result"] for s in steps]
    short = [min(w, s["answer"] + min(s["call"], CALL) + min(s["result"], RESULT)) for w, s in zip(whole, steps)]
    sums = lambda xs: [sum(xs[:i]) for i in range(len(xs) + 1)]
    return whole, short, sums(whole), sums(short)


def replay(steps, first, start, context, ms, mark, whole, tokens=0, grow=None, least=None, deeper=False, down=0):
    """The log's steps under a rule of shedding as engine serve applies it (server.rs `rendered`), with the checkpoint
    at the edge. A prompt of `mark` tokens or more, and `grow` more than the last shed left (a quarter of the mark
    unless given), puts all but its newest `whole` steps into the short form; with `tokens`, only as many of those
    newest steps stay whole as leave `tokens` or fewer out of their short form, the newest one however long. A shed
    that frees less than `least` (an eighth of the mark unless given) is not taken, or with `deeper` leaves fewer steps
    whole until it frees that much; with `down`, fewer until the prompt is `down` or less. The first `start` tokens
    (the system text and the tools) are never read again. Returns the sheds, the tokens they read again, the largest
    prompt, the prompt's mean over the requests, the seconds of writing, and the first request whose prompt leaves no
    quarter of the context for the reply (None: none does)."""
    grow, least = mark // 4 if grow is None else grow, mark // 8 if least is None else least
    _, _, W, S = forms(steps)
    size = lambda edge, n: first + S[edge] + W[n] - W[edge]  # a prompt of n steps, the first `edge` of them short
    edge = floor = sheds = again = largest = total = 0
    writing, full, at = 0.0, None, []
    for n, s in enumerate(steps):  # request n + 1, whose prompt holds the n steps before it
        prompt, after = size(edge, n), n - edge
        if prompt >= max(mark, floor + grow) and after > 1:
            keep = min(whole, after)
            while tokens and keep > 1 and W[n] - W[n - keep] - (S[n] - S[n - keep]) > tokens:
                keep -= 1
            new = size(n - keep, n)
            while keep > 1 and (deeper and prompt - new < least or down and new > down):
                keep -= 1
                new = size(n - keep, n)
            if keep < after and prompt - new >= least:
                # Read again from the old edge, less the four tokens of the step's opening tags (as the log says).
                again += new - (start if edge == 0 else first + S[edge] - 5)
                sheds, edge, floor, prompt = sheds + 1, n - keep, new, new
                at.append(n + 1)
        writing += (s["think"] + s["answer"] + s["call"]) * ms(prompt) / 1000
        largest, total = max(largest, prompt), total + prompt
        full = n + 1 if full is None and prompt + context // 4 > context else full
    return dict(sheds=sheds, again=again, largest=largest, mean=total / len(steps), writing=writing, full=full, at=at)


def rules(rows, path):
    """The --rules table (the docstring)."""
    start = context = 0
    for line in open(path, encoding="utf-8", errors="replace"):
        if m := START.match(line):
            start = start or int(m[1])
        elif m := SERVING.match(line):
            context = int(m[1])
    context = context or 131072
    _, steps = pace(rows)
    whole, short, _, _ = forms(steps)
    logged = [r["shed"] for r in rows if r["shed"]]
    read = sum(s["again"] for s in logged) / sum(s["seconds"] for s in logged) if logged else READ
    if logged:
        print("the log's sheds: the steps each put away, short (by the log: what they held whole less what the shed freed;")
        print("and by this arithmetic), and what it read again: those steps short, the steps it left whole, the tags between")
        edge, kept = 0, 0
        for r in rows:
            if r["shed"]:
                new = edge + r["shed"]["steps"]
                known = sum(whole[edge:new]) - r["shed"]["before"] + r["shed"]["after"]
                gap = rows[0]["prompt"] - 1 - start if edge == 0 else 4  # from the checkpoint to the old edge: the first step's start, or its tags
                left = r["shed"]["again"] - known - gap
                kept += left
                print(f"  request {r['n']:>4}: steps {edge + 1} to {new}, {known} by the log, {sum(short[edge:new])} by the arithmetic; read again {r['shed']['again']} = {known} + {left} left whole + {gap}")
                edge = new
        again = sum(s["again"] for s in logged)
        print(f"the log: {len(logged)} sheds read again {again} tokens in {sum(s['seconds'] for s in logged):.0f} s, {read:.1f} tokens a second; {kept} of them ({100 * kept / again:.0f}%) the steps they left whole")
    else:
        print(f"the log has no shed: the short form as fitted, and reading again at {read:.0f} tokens a second")
    big = max(range(len(steps)), key=lambda i: whole[i])
    print(f"the log's {len(steps)} steps: {sum(whole) / len(steps):.0f} tokens whole and {sum(short) / len(steps):.0f} short on average, "
          f"{sum(whole) / len(steps) - sum(short) / len(steps):.0f} left out; the largest {whole[big]} whole (request {rows[big]['n']}'s reply, {steps[big]['think']} of it thinking, and what came back)")
    ms = charge(rows)
    mark, keep = launcher(context)
    run = lambda ctx, **rule: replay(steps, rows[0]["prompt"], start, ctx, ms, **rule)
    base = run(context, mark=mark, whole=keep)
    both = lambda p: p["writing"] + p["again"] / read
    if logged:
        print(f"the launcher's rule replayed sheds at requests {', '.join(map(str, base['at']))}; the log's were at {', '.join(str(r['n']) for r in rows if r['shed'])}")
    print(f"writing charged at {1000 / ms(10000):.1f} tok/s at a prompt of 10,000, {1000 / ms(30000):.1f} at 30,000, {1000 / ms(50000):.1f} at 50,000, {1000 / ms(70000):.1f} at 70,000")
    print(f"context {context}: the rules against the launcher's ({mark} and {keep} steps whole)")
    print(f"{'rule':<74} sheds  read again        largest   mean  writing    both  against it  no room from")

    def line(name, ctx=context, against=base, **rule):
        p = run(ctx, **rule)
        full = f"request {p['full']}" if p["full"] else "never"
        print(f"{name:<74} {p['sheds']:>5} {p['again']:>7} = {p['again'] / read:>4.0f} s {p['largest']:>7} {p['mean']:>6.0f} {p['writing']:>6.0f} s {both(p):>5.0f} s {both(p) - both(against):>+8.0f} s  {full}")

    m8, m4, m2 = mark // 8, mark // 4, mark // 2
    line("never", mark=1 << 60, whole=keep)
    line(f"the launcher's: {mark}, {keep} steps whole", mark=mark, whole=keep)
    line(f"  and of those, no more than leave 4,096 tokens out of their short form", mark=mark, whole=keep, tokens=4096)
    for t in (1024, 2048, 6144, 8192):
        line(f"  and of those, no more than leave {t:,} tokens out", mark=mark, whole=keep, tokens=t)
    for k in (1, 2):
        if k < keep:
            line(f"  {k} step{'s' * (k > 1)} whole", mark=mark, whole=k)
    line(f"  a shed frees a quarter of the mark ({m4}), else it leaves fewer whole", mark=mark, whole=keep, least=m4, deeper=True)
    line(f"  a shed frees half of the mark ({m2}), else it leaves fewer whole", mark=mark, whole=keep, least=m2, deeper=True)
    line(f"  a shed leaves fewer whole until the prompt is half of the mark ({m2})", mark=mark, whole=keep, down=m2)
    line(f"  the next shed after {m8} more (an eighth of the mark), not a quarter", mark=mark, whole=keep, grow=m8)
    line(f"  the next shed after {m2} more (half of the mark), not a quarter", mark=mark, whole=keep, grow=m2)
    for other in (context * 5 // 16, context * 7 // 16, context // 2):
        line(f"  a mark of {other}", mark=other, whole=keep)
        line(f"  a mark of {other}, and no more whole than leave 4,096 tokens out", mark=other, whole=keep, tokens=4096)
    for smaller in (c for c in (65536, 32768) if c < context):
        mark, keep = launcher(smaller)
        at = run(smaller, mark=mark, whole=keep)
        print(f"context {smaller}, the same steps (a client would act on them sooner): the launcher's {mark} and {keep} steps whole")
        line(f"the launcher's: {mark}, {keep} steps whole", ctx=smaller, against=at, mark=mark, whole=keep)
        line(f"  and of those, no more than leave 4,096 tokens out", ctx=smaller, against=at, mark=mark, whole=keep, tokens=4096)


def shed(rows):
    speed, steps = pace(rows)
    whole = lambda s: s["think"] + s["answer"] + s["call"] + s["result"]
    short = lambda s: s["answer"] + (90 if s["call"] > 600 else s["call"]) + min(s["result"], 150)

    def run(mark, keep):
        held, sizes, clean, again, seconds, peak, sheds = rows[0]["prompt"], [], 0, 0, 0.0, 0, 0
        for n, s in enumerate(steps):
            seconds += (s["think"] + s["answer"] + s["call"]) / speed(held)
            sizes.append(whole(s))
            held += sizes[-1]
            peak = max(peak, held)
            if mark and held >= mark and n - keep >= clean:
                for i in range(clean, n - keep + 1):
                    sizes[i] = min(sizes[i], short(steps[i]))
                again += sum(sizes[clean:])
                clean, sheds, held = n - keep + 1, sheds + 1, rows[0]["prompt"] + sum(sizes)
        return held, peak, sheds, again, seconds

    print("shed at (held)  steps left whole  held at the end    peak  sheds  read again  writing  both")
    for mark, keep in ((0, 0), (32000, 2), (32000, 4), (48000, 2), (48000, 4), (48000, 8), (64000, 4)):
        held, peak, sheds, again, seconds = run(mark, keep)
        print(f"{mark or 'never':>14} {keep if mark else '':>17} {held:>16} {peak:>7} {sheds:>6} {again:>6} = {again / READ:>4.0f} s {seconds:>6.0f} s {seconds + again / READ:>5.0f} s")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    rows = read(sys.argv[1])
    if not rows:
        sys.exit("no request's line in that log")
    totals(rows)
    if "--table" in sys.argv:
        table(rows)
    if "--shed" in sys.argv:
        shed(rows)
        served(rows)
    if "--rules" in sys.argv:
        rules(rows, sys.argv[1])
