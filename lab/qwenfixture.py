"""References for the engine's text side of Qwen3.8-Flash-Next (`tokenizer.rs`, `qwen.rs`), from llama.cpp.

    python -I lab/qwenfixture.py letters [UNICODE-DATA.cpp]          # engine/src/tokenizer/letters.rs, to stdout
    python -I lab/qwenfixture.py tekken [UNICODE-DATA.cpp]           # engine/src/tokenizer/cats.rs, to stdout
    python -I lab/qwenfixture.py texts LLAMA-TOKENIZE.exe MODEL.gguf OUT.bin [TEXTS.json]
    python -I lab/qwenfixture.py nemo LLAMA-TOKENIZE.exe MODEL.gguf OUT_DIR
    python -I lab/qwenfixture.py prompts SERVER.exe MODEL.gguf TEMPLATE.gguf OUT_DIR [PORT]
    python -I lab/qwenfixture.py replies SERVER.exe MODEL.gguf TEMPLATE.gguf OUT_DIR [PORT]
    python -I lab/qwenfixture.py show MODEL.gguf FILE.bin ...            # a file of token sequences as text, to stdout
    python -I lab/qwenfixture.py same A.gguf B.gguf                      # what the text side reads of two files, compared

letters: the classes of characters the pre-tokenizer `qwen35` tells apart (letters and marks, numbers), as
    tables of where they start and stop, from Python's Unicode data (15.0) and the one range Unicode 15.1 added
    (CJK Extension I), which is the version of llama.cpp's own table. Given llama.cpp's `src/unicode-data.cpp`,
    it also says at how many characters the two disagree (none, when this was written).
tekken: the categories the pre-tokenizer `tekken-num3` tells apart (NemoChonk-Nano's), from the same data in the same way;
    given llama.cpp's table, at how many characters the two disagree (none, when this was written).
texts: a few hundred texts (code, prose in several scripts, whitespace, emoji, special tokens and the chat
    template's markers written in text) cut into tokens by llama.cpp's tool, as the engine's sequence files
    (u32 count, then per sequence u32 length and its tokens). Each must decode to its text again.
    `engine tokcheck MODEL.gguf OUT.bin` compares the engine's tokenizer with it.
    With TEXTS.json (a list of objects, each with a `text`) those texts in their place, all in one run of the tool:
    engine/fixtures/nemo-texts.bin is engine/fixtures/tekken-pieces.json's texts so, by NemoChonk-Nano's file.
nemo: the requests of OUT_DIR/nemo-requests.json as the chat template of MODEL.gguf (NemoChonk-Nano's) renders them in
    Jinja2: each one's text into its `prompt` there, and the tokens into OUT_DIR/nemo-requests.bin. The special tokens
    that the template writes are tokens; all else is text, and what stands between two of them llama.cpp's tool cuts as
    one. `engine servecheck MODEL.gguf nemo-requests.json nemo-requests.bin` compares the engine's.
prompts: requests to /v1/chat/completions as llama.cpp's server renders them with the chat template of
    TEMPLATE.gguf (Flash-Next's own) and tokenizes them, into OUT_DIR as qwen-requests.json, qwen-requests.bin,
    qwen-prompts.txt; every request is also rendered by the template in Jinja2 (transformers' way), and the two
    are compared. `engine servecheck TEMPLATE.gguf qwen-requests.json qwen-requests.bin` compares the engine's.
replies: a few short replies of MODEL on the GPU to requests with tools, rendered with TEMPLATE.gguf's template:
    the reply's tokens (/completion, the most likely token each time) and what llama.cpp's server reads from the
    same reply (/v1/chat/completions at temperature 0), into OUT_DIR/qwen-replies.json, for `cargo test`.
same: the headers of two model files, as far as the text side reads them: the tokenizer's settings and the
    sampling, each where the two files differ; whether the tokens, merges and token types are the same entry for
    entry, and the chat templates the same characters.

MODEL.gguf is Qwen3.8-27B: it has Flash-Next's vocabulary, merges and pre-tokenizer, and llama.cpp can load it
(Flash-Next's first file alone it cannot). Its own chat template is another (Unsloth's), so the server is given
Flash-Next's with --chat-template-file.
"""
import base64
import json
import os
import struct
import subprocess
import sys
import tempfile
import time
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path

LAB = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB))  # run with -I, which leaves the script's own directory out

from gguf_bytes import header  # noqa: E402

N_CODEPOINTS = 0x110000
CJK_EXT_I = range(0x2EBF0, 0x2EE5E)  # Unicode 15.1, Lo


def classes():
    """Per code point: 1 letter or mark, 2 number, 0 anything else."""
    out = bytearray(N_CODEPOINTS)
    for c in range(N_CODEPOINTS):
        cat = unicodedata.category(chr(c))
        out[c] = 1 if cat[0] in "LM" else 2 if cat[0] == "N" else 0
    for c in CJK_EXT_I:
        out[c] = 1
    return out


def bounds(cls, k):
    """Where runs of class k start and end: a code point is of class k when an odd number of these are at or below it."""
    out, inside = [], False
    for c in range(N_CODEPOINTS):
        if (cls[c] == k) != inside:
            out.append(c)
            inside = not inside
    return out


def disagree(cls, unicode_data, of):
    """Says at how many code points `cls` is not what llama.cpp's table (its `src/unicode-data.cpp`) gives: `of` a code
    point's flags there (0x2 number, 0x4 letter, with 0x200 lower case, 0x400 upper case and 0x1000 title case, 0x10 mark)
    and whether it is in the table's set of white space."""
    import re
    src = Path(unicode_data).read_text(encoding="utf-8")
    body = src.split("unicode_ranges_flags = {", 1)[1].split("};", 1)[0]
    space = {int(c, 16) for c in re.findall(r"0x([0-9A-Fa-f]+)", src.split("unicode_set_whitespace = {", 1)[1].split("};", 1)[0])}
    pairs = [(int(a, 16), int(b, 16)) for a, b in re.findall(r"\{0x([0-9A-Fa-f]+), 0x([0-9A-Fa-f]+)\}", body)]
    theirs = bytearray(N_CODEPOINTS)
    for (s, f), (e, _) in zip(pairs, pairs[1:]):
        for c in range(s, min(e, N_CODEPOINTS)):
            theirs[c] = of(f, c in space)
    print(f"// llama.cpp's table and this one disagree at {sum(a != b for a, b in zip(cls, theirs))} code points", file=sys.stderr)


def table(name, typ, what, b, form):
    rows = [", ".join(form(x) for x in b[i:i + 12]) for i in range(0, len(b), 12)]
    return f"/// {what}\npub(super) const {name}: [{typ}; {len(b)}] = [\n" + "".join(f"    {r},\n" for r in rows) + "];\n"


def code(x):
    return f"0x{x:05X}"


# Per general category the bit `tekken` writes: a number, a letter of upper case, of lower case, of no case, a mark, a
# letter of title case. White space (the White_Space property) is SPACE.
CATS = {"Nd": 1, "Nl": 1, "No": 1, "Lu": 2, "Ll": 4, "Lm": 8, "Lo": 8, "Mn": 16, "Mc": 16, "Me": 16, "Lt": 64}
SPACE = 32
WHITE_SPACE = {*range(0x9, 0xE), 0x20, 0x85, 0xA0, 0x1680, *range(0x2000, 0x200B), 0x2028, 0x2029, 0x202F, 0x205F, 0x3000}


def tekken(unicode_data=None):
    cls = bytearray(CATS.get(unicodedata.category(chr(c)), 0) | (SPACE if c in WHITE_SPACE else 0) for c in range(N_CODEPOINTS))
    for c in CJK_EXT_I:
        cls[c] = CATS["Lo"]
    if unicode_data:
        letter = lambda f: 2 if f & 0x400 else 4 if f & 0x200 else 64 if f & 0x1000 else 8
        disagree(cls, unicode_data, lambda f, space: (1 if f & 0x2 else 0) | (letter(f) if f & 0x4 else 0) | (16 if f & 0x10 else 0) | (SPACE if space else 0))
    starts = [c for c in range(N_CODEPOINTS) if c == 0 or cls[c] != cls[c - 1]]
    print("//! Categories of characters for the pre-tokenizer `tekken-num3`, in Unicode 15.1, the version of llama.cpp's table.\n"
          "//! A character has the category of the last start at or below it.\n"
          "//! Written by `python -I lab/qwenfixture.py tekken`.\n")
    print(table("STARTS", "u32", "Where a run of characters of one category begins.", starts, code))
    print(table("CATS", "u8", "The category of each run: a sum of the bits that `tekken.rs` names.", [cls[c] for c in starts], str), end="")


def letters(unicode_data=None):
    cls = classes()
    if unicode_data:
        disagree(cls, unicode_data, lambda f, _: 1 if f & 0x14 else 2 if f & 0x2 else 0)
    print("//! Classes of characters for the pre-tokenizer `qwen35`, in Unicode 15.1, the version of llama.cpp's table.\n"
          "//! A character is of a class when an odd number of its table's entries are at or below it.\n"
          "//! Written by `python -I lab/qwenfixture.py letters`.\n")
    print(table("LETTERS", "u32", "Letters and marks: \\p{L} and \\p{M}.", bounds(cls, 1), code))
    print(table("NUMBERS", "u32", "Numbers: \\p{N}.", bounds(cls, 2), code), end="")


REPO = LAB.parent
# Written here, for what the repository's own files lack: other scripts and languages, emoji, odd whitespace.
TEXTS = [
    "Hello, world!", "What is the capital of France?", "don't, won't, I'LL, they'RE, we've, she'd, it's, 'tis",
    "Ich weiß es nicht. Größe, Äpfel, Übermut — „Anführungszeichen“ und ‚halbe‘.",
    "Le cœur a ses raisons que la raison ne connaît point. Ça va? À bientôt, Noël, garçon, élève.",
    "¿Dónde está la biblioteca? ¡Olé! Mañana, señor, pingüino.",
    "Ελληνικά: Η γρήγορη καφέ αλεπού πηδάει πάνω από τον τεμπέλη σκύλο. ΑΒΓΔ αβγδ ς",
    "Русский: Съешь же ещё этих мягких французских булок, да выпей чаю. ЁЖИК ёжик",
    "Українська: Чуєш їх, доцю, га? Кумедна ж ти, прощайся без ґольфів!",
    "中文：快速的棕色狐狸跳过了懒狗。我们在北京学习人工智能，２０２４年。",
    "日本語：いろはにほへと ちりぬるを。カタカナ、ひらがな、漢字。ｶﾀｶﾅ半角。",
    "한국어: 다람쥐 헌 쳇바퀴에 타고파. 안녕하세요, 세계!",
    "العربية: نص حكيم له سر قاطع وذو شأن عظيم مكتوب على ثوب أخضر. مَرْحَبًا ١٢٣",
    "עברית: דג סקרן שט בים מאוכזב ולפתע מצא חברה. שָׁלוֹם",
    "हिन्दी: ऋषियों को सताने वाले दुष्ट राक्षसों के राजा रावण का सर्वनाश करने वाले विष्णुवतार भगवान श्रीराम। १२३",
    "ไทย: เป็นมนุษย์สุดประเสริฐเลิศคุณค่า กว่าบรรดาฝูงสัตว์เดรัจฉาน ๑๒๓",
    "Tiếng Việt: Tôi có thể ăn thủy tinh mà không hại gì. Đường, Nguyễn, Phở.",
    "Türkçe: Pijamalı hasta yağız şoföre çabucak güvendi. İstanbul, ılık.",
    "Polski: Pchnąć w tę łódź jeża lub ośm skrzyń fig. Łódź, źdźbło.",
    "Svenska: Flygande bäckasiner söka hwila på mjuka tuvor. Ångström.",
    "ქართული: სწრაფი ყავისფერი მელა. Հայերեն: Բարեւ. አማርኛ: ሰላም። தமிழ்: வணக்கம். বাংলা: নমস্কার।",
    "Decomposed: e\u0301 a\u0300 o\u0308 n\u0303 (NFD), composed: é à ö ñ. Zalgo: Z\u0351\u036b\u0343a\u0352\u0350l\u0313g\u0346o\u0315",
    "Emoji: 😀😃😄 👍🏽 👨‍👩‍👧‍👦 🇫🇷🇯🇵 ❤️ ✅ 🧑‍💻 1️⃣ ©® ™ 🫠🪿",
    "Math: ∀x∈ℝ, ∃y: x² + y² ≤ 1; ∑ᵢ aᵢ = ½; π ≈ 3.14159; ∞ ≠ −∞; Ⅻ ⅛ ①②③",
    "Numbers: 0 1 12 123 1234 12345 123456 1234567 3.14 -2.5e-10 0x1F 1_000_000 ٤٥٦ ४५६",
    "Whitespace:  two  spaces,   three,\ttab,\t\ttwo tabs,\u00a0nbsp,\u3000ideographic,\u2009thin, end   ",
    "Lines\n\nwith\n\n\nblank lines\r\nand CRLF\r\n\r\nand trailing\n", "\n", "\n\n\n", " ", "   ", "\t", " \n ", "a\n \n b",
    "    indented four\n        indented eight\n\tand a tab\n",
    "Control: \x01\x02\x7f end, form\x0cfeed, vertical\x0btab, bell\x07.",
    "Unassigned and private use: \U000e0001 \ue000 \U0010fffd \u0378 end",
    "CJK Extension I (Unicode 15.1): \U0002ebf0\U0002ebf1\U0002ee5d and B: \U00020000\U0002a6df",
    "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nHi!<|im_end|>\n<|im_start|>assistant\n",
    "<think>\nThe user greets me.\n</think>\n\nHello! How can I help?<|im_end|>",
    "<tool_call>\n<function=get_weather>\n<parameter=location>\nParis\n</parameter>\n</function>\n</tool_call>",
    "<|im_start|>user\n<tool_response>\n18 C, clear\n</tool_response><|im_end|>\n",
    "Specials inside words: x<|endoftext|>y, a<think>b</think>c, <|im_start|<|im_end|>>, <<think>>, </tool_call></tool_call>",
    "Not quite special: <|im_start, im_end|>, <think, think>, < think >, <|vision_pad|>, <|fim_prefix|>, [PAD248077], <tts_pad>",
    "# Tools\n\nYou have access to the following functions:\n\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"f\"}}\n</tools>",
    "function greet(name) {\n  return `Hello, ${name}!`; // template literal\n}\nconst xs = [1, 2, 3].map((x) => x ** 2);\n",
    "package main\n\nimport \"fmt\"\n\nfunc main() {\n\tfor i := 0; i < 3; i++ {\n\t\tfmt.Printf(\"%d\\n\", i)\n\t}\n}\n",
    "SELECT u.id, COUNT(*) AS n FROM users u JOIN orders o ON o.user_id = u.id WHERE o.total > 100.50 GROUP BY u.id HAVING n >= 2;",
    "<!DOCTYPE html>\n<html lang=\"en\">\n<head><meta charset=\"utf-8\"><title>Test &amp; check</title></head>\n<body><p class='x'>Hi</p></body>\n</html>\n",
    "#include <stdio.h>\nint main(void) {\n    printf(\"%s\\n\", \"hi\");\n    return 0;\n}\n",
    "fn main() {\n    let v: Vec<u32> = (0..10).filter(|x| x % 2 == 0).collect();\n    println!(\"{v:?}\");\n}\n",
    "def f(x: int) -> list[int]:\n    \"\"\"Doc.\"\"\"\n    return [i ** 2 for i in range(x) if i % 3]\n\n\nclass A:\n    pass\n",
    "$ git log --oneline | head -3 && echo \"done\" > /dev/null 2>&1; ls -la ~/.config\n",
    "{\"key\": \"value\", \"n\": [1, 2.5, -3e7, true, false, null], \"nested\": {\"a\": {\"b\": \"c\\\"d\\\\e\"}}}",
    "URL: https://example.com/path/to/page?query=1&b=two#frag, email: someone@example.org, path C:\\Users\\x\\file.txt",
    "base64: SGVsbG8gV29ybGQhIFRoaXMgaXMgYSB0ZXN0IG9mIGJhc2U2NA== and hex deadbeef0123456789abcdef",
    "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    "!!!!!!!!!!!!!!!!!!!!..........??????????----------==========__________**********",
    "                                                                                    x",
    "'s 'S 'Re 'vE 'Ll 'D 'x '' ''s rock'n'roll O'Neil",
]


def repo_chunks(lines_per=16, per_file=2):
    """Pieces of the repository's own files: Rust, Python, shell, Markdown, JSON. Only files that git tracks:
    what this writes is a tracked fixture, so nothing may go into it that is not in the repository itself."""
    out = []
    tracked = set(subprocess.run(["git", "ls-files"], cwd=REPO, capture_output=True, text=True, check=True).stdout.split())
    files = (sorted((REPO / "engine/src").glob("*.rs")) + sorted(LAB.glob("*.py")) + sorted(REPO.glob("*.sh"))
             + sorted((REPO / "docs").glob("*.md")) + sorted((REPO / "results").glob("*.md")) + [REPO / "engine/fixtures/serve-requests.json"])
    files = [f for f in files if f.relative_to(REPO).as_posix() in tracked]
    for f in files:
        lines = f.read_text(encoding="utf-8").splitlines(keepends=True)
        step = max(lines_per, len(lines) // per_file)
        out += ["".join(lines[i:i + lines_per]) for i in range(0, len(lines), step)][:per_file]
    return [t for t in out if t.strip()]


def wiki_rows(n=60):
    import pyarrow.parquet as pq
    git = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=REPO, capture_output=True, text=True, check=True)
    main = Path(git.stdout.strip()).parent  # the main checkout, which holds the models
    rows = [r for r in pq.read_table(main / "models/wikitext/wikitext-2-raw-v1/test-00000-of-00001.parquet").column("text").to_pylist() if r.strip()]
    return rows[::len(rows) // n][:n]


def decoder(model):
    """Token -> bytes, from the vocabulary (GPT-2's byte characters); special and user-defined tokens as written."""
    meta, _ = header(model, ("tokenizer.ggml.tokens", "tokenizer.ggml.token_type"))
    byte_of = {}
    printable = [*range(33, 127), *range(161, 173), *range(174, 256)]
    for b in range(256):
        byte_of[chr(b if b in printable else 256 + sum(x not in printable for x in range(b)))] = b
    tokens, types = meta["tokenizer.ggml.tokens"], meta["tokenizer.ggml.token_type"]
    return lambda ids: b"".join(tokens[i].encode() if types[i] in (3, 4) else bytes(byte_of[c] for c in tokens[i]) for i in ids)


def write_sequences(path, seqs):
    """As the engine reads sequences: u32 count, then per sequence u32 length and its tokens."""
    Path(path).write_bytes(struct.pack("<I", len(seqs)) + b"".join(struct.pack(f"<I{len(s)}I", len(s), *s) for s in seqs))


def read_tokens(path):
    """The token sequences of a file in any of the forms the repository keeps them: a file of sequences (as
    write_sequences), bare u32 tokens (one sequence, as `engine run` reads a prompt), or JSON (a list of ids, or
    of lists of ids)."""
    data = Path(path).read_bytes()
    if str(path).endswith(".json"):
        j = json.loads(data)
        return [j] if all(isinstance(t, int) for t in j) else j
    n, at, seqs = struct.unpack_from("<I", data)[0], 4, []
    while len(seqs) < n and at + 4 <= len(data) and at + 4 + 4 * struct.unpack_from("<I", data, at)[0] <= len(data):
        k = struct.unpack_from("<I", data, at)[0]
        seqs.append(struct.unpack_from(f"<{k}I", data, at + 4))
        at += 4 + 4 * k
    return seqs if len(seqs) == n and at == len(data) else [struct.unpack(f"<{len(data) // 4}I", data)]


def show(model, *files):
    """Each sequence of FILES as text, decoded with MODEL's vocabulary, under a line '===== FILE N'."""
    decode = decoder(model)
    for path in files:
        for i, s in enumerate(read_tokens(path)):
            sys.stdout.buffer.write(f"===== {path} {i}\n".encode() + decode(s) + b"\n")


def same(a, b):
    """What the text side reads of two model files' headers, compared (no tensor is read)."""
    arrays = ("tokenizer.ggml.tokens", "tokenizer.ggml.merges", "tokenizer.ggml.token_type")
    (ma, _), (mb, _) = header(a, arrays), header(b, arrays)
    print(f"A: {Path(a).name}, {ma.get('general.architecture')}\nB: {Path(b).name}, {mb.get('general.architecture')}")
    for k in sorted(set(ma) | set(mb)):
        if k.startswith(("tokenizer.", "general.sampling.")) and k not in arrays and k != "tokenizer.chat_template":
            print(f"  {k}: {ma.get(k, '(not set)')!r}" + ("" if ma.get(k) == mb.get(k) else f" in A, {mb.get(k, '(not set)')!r} in B"))
    for k in arrays:
        x, y = ma[k], mb[k]
        differ = sum(p != q for p, q in zip(x, y)) + abs(len(x) - len(y))
        print(f"  {k}: {len(x)} and {len(y)} entries, {differ} differ")
    ta, tb = ma.get("tokenizer.chat_template", ""), mb.get("tokenizer.chat_template", "")
    at = next((i for i, (p, q) in enumerate(zip(ta, tb)) if p != q), min(len(ta), len(tb)))
    print(f"  chat template: {len(ta)} and {len(tb)} characters, " + ("the same" if ta == tb else f"first different at character {at}: {ta[at:at + 80]!r} against {tb[at:at + 80]!r}"))


def tokenized(tool, model, all_texts, special=True):
    """Each text's tokens by llama.cpp's tool, in one run of it: the texts stand in one file with a control token between
    them that none of them spells, by which the tool cuts what it reads before anything else. Without `special`, one run
    a text, and a special token that a text spells is text."""
    meta, _ = header(model, ("tokenizer.ggml.tokens", "tokenizer.ggml.token_type"))
    joint = next(i for i, (t, kind) in enumerate(zip(meta["tokenizer.ggml.tokens"], meta["tokenizer.ggml.token_type"])) if kind == 3 and not any(t in text for text in all_texts))
    word, decode = meta["tokenizer.ggml.tokens"][joint], decoder(model)
    seqs = []
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "text.txt"
        for text in [word.join(all_texts)] if special else all_texts:
            f.write_bytes(text.encode("utf-8"))
            printed = subprocess.run([str(Path(tool).resolve()), "-m", model, "-f", str(f), "--ids", "--no-bos", "--no-escape", "--log-disable", *([] if special else ["--no-parse-special"])],
                                     capture_output=True, encoding="utf-8", errors="replace", check=True).stdout
            seqs.append([])
            for t in json.loads([line for line in printed.splitlines() if line.startswith("[")][-1]):
                if special and t == joint:
                    seqs.append([])
                else:
                    seqs[-1].append(t)
    for text, s in zip(all_texts, seqs, strict=True):
        assert decode(s) == text.encode("utf-8"), f"llama.cpp's tokens do not decode to the text: {text[:80]!r}"
    return seqs


def nemo(tool, model, out_dir):
    import jinja2

    def refused(why):
        raise ValueError(why)

    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
    env.globals["raise_exception"] = refused
    env.filters["tojson"] = lambda v: json.dumps(v, ensure_ascii=False)
    meta, _ = header(model, ("tokenizer.chat_template", "tokenizer.ggml.tokens", "tokenizer.ggml.token_type"))
    source, marks = meta["tokenizer.chat_template"], {}
    special = [(t, i) for i, (t, kind) in enumerate(zip(meta["tokenizer.ggml.tokens"], meta["tokenizer.ggml.token_type"])) if kind == 3]
    special_ids = dict(special)
    # Each special token that the template spells becomes a character for private use in it, by which it is told from a
    # message that spells the same. The first two, which the template is handed, are written so too.
    for k, (t, i) in enumerate(sorted(special, key=lambda s: -len(s[0]))):
        if t in source or t in ("<s>", "</s>"):
            source, marks[chr(0xE000 + k)] = source.replace(t, chr(0xE000 + k)), (t, i)
    bos, eos = (next(c for c, (t, _) in marks.items() if t == name) for name in ("<s>", "</s>"))
    template = env.from_string(source)

    def arguments(text):
        try:
            return json.loads(text)
        except ValueError:
            return text

    path = Path(out_dir) / "nemo-requests.json"
    bodies = json.loads(path.read_text(encoding="utf-8"))
    runs = []  # per request its marks' numbers and the texts between them, in turn
    for body in bodies:
        messages = json.loads(json.dumps(body["messages"]))
        for m in messages:
            m["role"] = "system" if m["role"] == "developer" else m["role"]
            for c in m.get("tool_calls") or []:
                c["function"]["arguments"] = arguments(c["function"]["arguments"])
        # The pictures of the conversation, in order: each one's tokens across and down, by its PNG's size. (Pictures this small are
        # not shrunk, only rounded up to whole tokens of 28 x 28 pixels.)
        shown = [base64.b64decode(p["image_url"]["url"].split(",")[1]) for m in messages if isinstance(m["content"], list) for p in m["content"] if p["type"] == "image_url"]
        grids = iter([[-(-int.from_bytes(png[at:at + 4]) // 28) for at in (16, 20)] for png in shown])
        kwargs = {k: body[k] for k in ("reasoning_effort", "response_format") if k in body}
        text, run = template.render(messages=messages, tools=body.get("tools"), bos_token=bos, eos_token=eos, **kwargs), [""]
        body["prompt"] = ""
        for c in text:
            put = [marks[c]] if c in marks else []
            if put and put[0][0] == "[IMG]":  # the template writes one mark for the whole of a picture
                nx, ny = next(grids)
                put = [t for row in range(ny) for t in [put[0]] * nx + [(name, special_ids[name]) for name in ["[IMG_BREAK]" if row + 1 < ny else "[IMG_END]"]]]
            for _, i in put:
                run += [i, ""]
            run[-1] += "" if put else c
            body["prompt"] += "".join(t for t, _ in put) or c
        assert next(grids, None) is None, "a picture that the template left out"
        runs.append(run)
    texts_of = sorted({t for run in runs for t in run if isinstance(t, str) and t})
    spells = [t for t in texts_of if any(s in t for s, _ in special)]
    plain = [t for t in texts_of if t not in spells]
    tokens = dict(zip(plain + spells, tokenized(tool, model, plain) + tokenized(tool, model, spells, special=False))) | {"": []}
    seqs = [[t for part in run for t in (tokens[part] if isinstance(part, str) else [part])] for run in runs]
    path.write_text(json.dumps(bodies, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    write_sequences(Path(out_dir) / "nemo-requests.bin", seqs)
    print(f"{len(bodies)} requests -> {sum(map(len, seqs))} tokens; {len(plain)} texts between special tokens, and {len(spells)} that spell one, cut by llama.cpp")


def texts(tool, model, out, given=None):
    if given:
        all_texts = [r["text"] for r in json.loads(Path(given).read_text(encoding="utf-8")) if r["text"]]
        seqs = tokenized(tool, model, all_texts)
        write_sequences(out, seqs)
        return print(f"{len(all_texts)} texts of {given} -> {sum(map(len, seqs))} tokens in {out}; each decodes to its text")
    tool = str(Path(tool).resolve())  # Windows does not start a program from a relative path with forward slashes
    decode = decoder(model)
    all_texts = TEXTS + repo_chunks() + wiki_rows()
    seqs = []
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "text.txt"
        for t in all_texts:
            f.write_bytes(t.encode("utf-8"))
            # --no-escape: the text as it stands; --no-bos: a prompt starts without one. Special tokens are parsed.
            printed = subprocess.run([tool, "-m", model, "-f", str(f), "--ids", "--no-bos", "--no-escape", "--log-disable"],
                                     capture_output=True, encoding="utf-8", errors="replace", check=True).stdout
            seqs.append(json.loads([line for line in printed.splitlines() if line.startswith("[")][-1]))
            assert decode(seqs[-1]) == t.encode("utf-8"), f"llama.cpp's tokens do not decode to the text: {t[:80]!r}"
    write_sequences(out, seqs)
    odd = sum(any(ord(c) > 127 for c in t) for t in all_texts)
    print(f"{len(all_texts)} texts ({len(TEXTS)} written here, the rest from the repository's files and WikiText; {odd} with "
          f"characters beyond ASCII) -> {sum(map(len, seqs))} tokens in {out}; each decodes to its text")


def post(url, body):
    request = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            return json.load(response)
    except urllib.error.HTTPError as e:
        return {"error": f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')}"}


WORKING_SET = 12  # GiB: the most of RAM a server of llama.cpp may hold of a mapped model file (`working_set`)


def working_set(pid, gib):
    """Windows: a hard maximum on a process's working set, so that the pages of a mapped model file beyond it go to the
    standby list, which Windows counts as available memory and serves again without a read; whether it was set.
    llama.cpp's server maps the whole of a model file, all of its experts included."""
    import ctypes
    import ctypes.wintypes as wt
    k32, adv = ctypes.WinDLL("kernel32", use_last_error=True), ctypes.WinDLL("advapi32", use_last_error=True)
    k32.GetCurrentProcess.restype = k32.OpenProcess.restype = wt.HANDLE
    k32.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
    k32.SetProcessWorkingSetSizeEx.argtypes = [wt.HANDLE, ctypes.c_size_t, ctypes.c_size_t, wt.DWORD]
    adv.OpenProcessToken.argtypes = [wt.HANDLE, wt.DWORD, ctypes.POINTER(wt.HANDLE)]

    class Privilege(ctypes.Structure):  # TOKEN_PRIVILEGES with one LUID_AND_ATTRIBUTES
        _fields_ = [("count", wt.DWORD), ("low", wt.DWORD), ("high", wt.LONG), ("attributes", wt.DWORD)]
    token, enabled = wt.HANDLE(), Privilege(1, 0, 0, 0x2)  # SE_PRIVILEGE_ENABLED: a larger maximum than the default needs it
    adv.OpenProcessToken(k32.GetCurrentProcess(), 0x20 | 0x8, ctypes.byref(token))  # TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY
    adv.LookupPrivilegeValueW(None, "SeIncreaseWorkingSetPrivilege", ctypes.byref(enabled, 4))
    adv.AdjustTokenPrivileges(token, False, ctypes.byref(enabled), 0, None, None)
    k32.CloseHandle(token)
    h = k32.OpenProcess(0x0100, False, pid)  # PROCESS_SET_QUOTA
    done = bool(h) and bool(k32.SetProcessWorkingSetSizeEx(h, 64 << 20, int(gib * (1 << 30)), 0x2 | 0x4))  # QUOTA_LIMITS_HARDWS_MIN_DISABLE | QUOTA_LIMITS_HARDWS_MAX_ENABLE
    k32.CloseHandle(h)
    return done


def start(server, model, template, port, gpu, log, extra=(), env=None):
    """llama-server with MODEL, TEMPLATE's chat template, and either everything on the GPU or as little loaded as possible
    (the weights left mapped, not repacked: the load reads the header alone); its working set held to WORKING_SET from
    its start. `extra`: more of its arguments; `env`: its environment. A server that does not come up is ended."""
    tmpl = Path(log).with_suffix(".jinja")
    tmpl.write_text(header(template, ("tokenizer.chat_template",))[0]["tokenizer.chat_template"], encoding="utf-8", newline="\n")
    place = ["-ngl", "99", "-c", "8192", "-fa", "on"] if gpu else ["-ngl", "0", "-dev", "none", "--no-repack", "-c", "2048"]
    cmd = [server, "-m", model, *place, "--no-warmup", "--jinja", "--chat-template-file", str(tmpl), "-np", "1", "-t", "8", "--port", port, *extra]
    proc = subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT, env=env)
    t0 = time.time()
    try:
        if not working_set(proc.pid, WORKING_SET):
            sys.exit(f"the server's working set could not be held to {WORKING_SET} GiB: not run")
        while True:
            assert proc.poll() is None and time.time() - t0 < 90, f"llama-server did not come up; see {log}"
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5)
                return proc, tmpl
            except OSError:
                time.sleep(0.5)
    except BaseException:
        proc.kill()
        proc.wait()
        raise


WEATHER = {"type": "function", "function": {
    "name": "get_weather",
    "description": "Get the current weather in a city.",
    "parameters": {"type": "object", "properties": {
        "location": {"type": "string", "description": "The city, e.g. Paris"},
        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"], "default": "celsius"},
        "days": {"type": "integer", "description": "How many days ahead, 0 for today.", "minimum": 0, "maximum": 1e1},
    }, "required": ["location"]},
}}
# Claude Code's Read tool, as it declares it (results/cache/client), shortened.
READ = {"type": "function", "function": {
    "name": "Read",
    "description": "Reads a file from the local filesystem.\n\nUsage:\n- The file_path parameter must be an absolute path, not a relative path",
    "parameters": {"$schema": "https://json-schema.org/draft/2020-12/schema", "type": "object", "properties": {
        "file_path": {"description": "The absolute path to the file to read", "type": "string"},
        "offset": {"description": "The line number to start reading from", "type": "integer", "minimum": 0, "maximum": 9007199254740991},
        "limit": {"description": "The number of lines to read", "type": "integer", "exclusiveMinimum": 0, "maximum": 9007199254740991},
    }, "required": ["file_path"], "additionalProperties": False},
}}
EDIT = {"type": "function", "function": {
    "name": "edit_files",
    "description": "Edit several files at once: «ünïcödé» \"quoted\" \\ back\tslash <b>tags</b> & 😀.",
    "parameters": {"type": "object", "properties": {
        "paths": {"type": "array", "items": {"type": "string"}},
        "ranges": {"type": "array", "items": {"type": "object", "properties": {"start": {"type": "integer"}, "end": {"type": "integer"}}}},
        "dry_run": {"type": "boolean", "default": False},
        "ratio": {"type": "number", "default": 0.5},
        "target": {"oneOf": [{"type": "string"}, {"type": "integer"}]},
        "meta": {"type": ["object", "null"]},
    }, "required": ["paths"]},
}}
NO_DESCRIPTION = {"type": "function", "function": {"name": "now", "parameters": {"type": "object", "properties": {}}}}
NO_PARAMETERS = {"type": "function", "function": {"name": "ping", "description": "Ping."}}


def call(id, name, arguments):
    return {"id": id, "type": "function", "function": {"name": name, "arguments": arguments}}


def user(text):
    return {"role": "user", "content": text}


def tool(id, text):
    return {"role": "tool", "tool_call_id": id, "content": text}


SYSTEM = {"role": "system", "content": "You are a careful assistant. Answer in one sentence."}
PARIS = call("c1", "get_weather", '{"location": "Paris"}')
TWO = [user("Compare the weather in Paris and in Oslo."),
       {"role": "assistant", "content": "", "reasoning_content": "I need both cities, one call each.", "tool_calls": [PARIS]},
       tool("c1", "18 C, clear"),
       {"role": "assistant", "content": None, "reasoning_content": "Now Oslo.", "tool_calls": [call("c2", "get_weather", '{"location":"Oslo","unit":"celsius","days":0}')]},
       tool("c2", "4 C, rain")]
ARGUMENTS = r'''{"paths":["src/a.rs","lab/ä b.py"],"ranges":[{"start":1,"end":2}],"dry_run":true,"ratio":1e3,"target":"here","meta":null,"z":{"q":"say \"hi\"\n\ttab <&'> 😀"},"n":-0.001}'''
RESULT = 'src/main.rs:12: // TODO: "fix" this\\that\n\tlab/x.py:3: # TODO <later> & \'soon\' é \U0001f600'

REQUESTS = [
    # The system message and the reasoning effort: the template's default (xhigh), each level, and no reasoning.
    {"messages": [user("What is the capital of France?")]},
    {"messages": [SYSTEM, user("Name a prime number.")], "reasoning_effort": "medium"},
    {"messages": [SYSTEM, user("Name a prime number.")], "reasoning_effort": "low"},
    {"messages": [SYSTEM, user("Name a prime number.")], "reasoning_effort": "xhigh"},
    {"messages": [user("Hello!")], "reasoning_effort": "medium"},
    {"messages": [{"role": "system", "content": " \n "}, user("Hello!")], "reasoning_effort": "medium"},
    {"messages": [{"role": "system", "content": ""}, user("Hello!")]},
    {"messages": [SYSTEM, user("Hello!")], "reasoning_effort": "none"},
    {"messages": [user("Hello!")], "reasoning_effort": "none"},
    # Tools: declared with and without a system message, at each effort.
    {"messages": [user("What is the weather in Paris?")], "tools": [WEATHER]},
    {"messages": [SYSTEM, user("What is the weather in Paris?")], "tools": [WEATHER, READ], "reasoning_effort": "medium"},
    {"messages": [{"role": "system", "content": "\t"}, user("Hi.")], "tools": [NO_DESCRIPTION, NO_PARAMETERS], "reasoning_effort": "low"},
    {"messages": [user("Hi.")], "tools": [EDIT], "reasoning_effort": "none"},
    # Earlier turns: an answer with its reasoning (kept: preserve_thinking), one without, whitespace around both.
    {"messages": [user("Hi."), {"role": "assistant", "content": "Hello! How can I help?", "reasoning_content": "A greeting.\nAnswer it."},
                  user("What is 2+2?")], "reasoning_effort": "medium"},
    {"messages": [SYSTEM, user("Hi."), {"role": "assistant", "content": "  Hello!\n\n", "reasoning_content": "\n  Greet back. \n"},
                  user("  And again?  \n"), {"role": "assistant", "content": "Hello again."}, user("Bye.")]},
    # Calls: one without text before it, one after a preamble, two in one message, results one after another.
    {"messages": [SYSTEM, user("What is the weather in Paris?"), {"role": "assistant", "content": None, "tool_calls": [PARIS]},
                  tool("c1", '{"temperature": 18, "sky": "clear"}')], "tools": [WEATHER]},
    {"messages": [user("What is the weather in Paris?"), {"role": "assistant", "content": "Let me look that up.", "tool_calls": [PARIS]},
                  tool("c1", "18 C")], "tools": [WEATHER], "reasoning_effort": "medium"},
    {"messages": TWO, "tools": [WEATHER]},
    {"messages": TWO + [{"role": "assistant", "content": "Paris is warmer: 18 C against 4 C.", "reasoning_content": "Compare."},
                        user("And tomorrow?")], "tools": [WEATHER], "reasoning_effort": "low"},
    {"messages": [user("Weather in Paris and Oslo?"),
                  {"role": "assistant", "content": "Both at once.", "reasoning_content": "Two calls.", "tool_calls": [PARIS, call("c2", "get_weather", '{"location":"Oslo"}')]},
                  tool("c1", "18 C"), tool("c2", "  4 C, rain\n")], "tools": [WEATHER]},
    # Arguments of every JSON kind, keys out of the schema's order, and a result with escapes and text beyond ASCII.
    {"messages": [{"role": "system", "content": "You work on a code base.\nBe brief."}, user("Fix the typos in src."),
                  {"role": "assistant", "content": None, "tool_calls": [call("e1", "edit_files", ARGUMENTS)]},
                  tool("e1", RESULT)], "tools": [EDIT, READ, WEATHER], "reasoning_effort": "medium"},
    {"messages": [user("Ping."), {"role": "assistant", "content": None, "tool_calls": [call("p", "ping", "{}")]}, tool("p", "pong")],
     "tools": [NO_PARAMETERS]},
    # Claude Code's shape: a Read call and its numbered lines back.
    {"messages": [{"role": "system", "content": "You are a Claude agent.\nCWD: C:\\scratch"}, user("What is the colour of the day? It is in note.txt."),
                  {"role": "assistant", "content": None, "reasoning_content": "I should read note.txt.",
                   "tool_calls": [call("toolu_1_0", "Read", '{"file_path": "C:/scratch/note.txt", "offset": 1, "limit": 2000}')]},
                  tool("toolu_1_0", "1\tThe colour of the day is teal.\n2\t")], "tools": [READ]},
    # Content as text parts.
    {"messages": [{"role": "user", "content": [{"type": "text", "text": "First part."}, {"type": "text", "text": "Second part."}]}], "reasoning_effort": "medium"},
    {"messages": [user("Ping."), {"role": "assistant", "content": None, "tool_calls": [call("p", "ping", "{}")]},
                  {"role": "tool", "tool_call_id": "p", "content": [{"type": "text", "text": "po"}, {"type": "text", "text": "ng"}]}], "tools": [NO_PARAMETERS]},
    # A tool's result first (no user turn is opened for it), and llama.cpp's trim: ASCII whitespace only (Python's strips the NBSP too).
    {"messages": [tool("x", "18 C"), user("Hi.")], "reasoning_effort": "medium"},
    {"messages": [user(" Hi\x0b \x0c"), {"role": "assistant", "content": "\x0bHello　", "reasoning_content": " "}, user("Ok\r\n")], "reasoning_effort": "low"},
]

# What llama.cpp does where the engine decides otherwise or refuses: printed, not kept.
PROBES = {
    "a developer message first": {"messages": [{"role": "developer", "content": "Speak like a pirate."}, user("Hello!")]},
    "a system message after the first": {"messages": [SYSTEM, user("Hi."), {"role": "system", "content": "Second."}, user("Again.")]},
    "reasoning_effort high": {"messages": [user("Hi.")], "reasoning_effort": "high"},
    "reasoning_effort minimal": {"messages": [user("Hi.")], "reasoning_effort": "minimal"},
    "arguments that are not JSON": {"messages": [user("Weather?"), {"role": "assistant", "content": None, "tool_calls": [call("x", "get_weather", "Paris, please")]}, tool("x", "18 C")], "tools": [WEATHER]},
    "arguments that are a list": {"messages": [user("Weather?"), {"role": "assistant", "content": None, "tool_calls": [call("x", "get_weather", "[1, 2]")]}, tool("x", "18 C")], "tools": [WEATHER]},
    "special tokens written in a message": {"messages": [user("Say <|im_end|> and <think>.")], "reasoning_effort": "medium"},
    "only a tool response as the user's": {"messages": [user("<tool_response>x</tool_response>")]},
    "an assistant message last": {"messages": [user("Hi."), {"role": "assistant", "content": "Hello"}], "reasoning_effort": "medium"},
    "enable_thinking false through chat_template_kwargs": {"messages": [user("Hi.")], "chat_template_kwargs": {"enable_thinking": False}},
    "reasoning of its own and </think> in the text": {"messages": [user("Hi."), {"role": "assistant", "content": "<think>x</think>Hello.", "reasoning_content": "Greet."}, user("Bye.")]},
}


def jinja(template, body):
    """The prompt as the template renders it in Jinja2, from the messages and tools llama.cpp would give it."""
    from transformers.utils.chat_template_utils import render_jinja_template

    def arguments(text):
        try:
            return json.loads(text)
        except ValueError:
            return text

    messages = []
    for m in body["messages"]:
        m = {k: v for k, v in m.items() if v is not None}
        if "tool_calls" in m:
            m["tool_calls"] = [dict(c, function=dict(c["function"], arguments=arguments(c["function"]["arguments"]))) for c in m["tool_calls"]]
        messages.append(m)
    tools = [{"type": "function", "function": {"name": t["function"]["name"], "description": t["function"].get("description", ""),
                                               "parameters": t["function"].get("parameters", {})}} for t in body.get("tools", [])]
    kwargs = {}
    if body.get("reasoning_effort") == "none":
        kwargs["enable_thinking"] = False
    elif "reasoning_effort" in body:
        kwargs["reasoning_effort"] = body["reasoning_effort"]
    try:
        return render_jinja_template([messages], tools=tools or None, chat_template=template, add_generation_prompt=True, **kwargs)[0][0]
    except Exception as e:  # the template's raise_exception, or a type error in it
        return f"error: {e}"


def prompts(server, model, template_model, out, port="8099", name="qwen", requests=REQUESTS, then=None):
    """The requests rendered and tokenized by llama.cpp's server, and by Jinja2, into OUT as NAME-requests.json, .bin and
    NAME-prompts.txt; `then(url)` is called with the server still up, after the probes."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    url = f"http://127.0.0.1:{port}"
    proc, tmpl = start(server, model, template_model, port, False, out / f"{name}-requests.server.log")
    template = tmpl.read_text(encoding="utf-8")
    seqs, texts = [], []
    try:
        for i, body in enumerate(requests):
            reply, other = post(url + "/apply-template", body), jinja(template, body)
            assert "error" not in reply, f"request {i}: {reply['error']}"
            text = reply["prompt"]
            at = next((k for k, (a, b) in enumerate(zip(text, other)) if a != b), min(len(text), len(other)))
            source = "Jinja2 gives the same" if text == other else f"Jinja2 differs at character {at}: {text[at - 40:at + 40]!r} against {other[at - 40:at + 40]!r}"
            seqs.append(post(url + "/tokenize", {"content": text, "parse_special": True})["tokens"])
            texts.append(f"===== request {i}: {source}\n{text}")
            print(f"request {i}: {len(seqs[-1])} tokens, {source}")
        for probe, body in PROBES.items():
            reply = post(url + "/apply-template", body)
            print(f"--- probe: {probe}\n{reply.get('prompt') or reply['error']}\n--- Jinja2: {jinja(template, body)}")
        if then:
            then(url)
    finally:
        proc.terminate()
        proc.wait()
    (out / f"{name}-requests.json").write_text(json.dumps(requests, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    write_sequences(out / f"{name}-requests.bin", seqs)
    (out / f"{name}-prompts.txt").write_text("\n".join(texts) + "\n", encoding="utf-8", newline="\n")
    for f in (out / f"{name}-requests.server.log", tmpl):
        f.unlink()
    print(f"{len(seqs)} requests written to {out}; the server is stopped")


LIST = {"type": "function", "function": {"name": "list_files", "description": "List the files in a directory.",
          "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "recursive": {"type": "boolean"}, "depth": {"type": "integer"}},
                         "required": ["path"]}}}
# Short replies, each at most LIMIT tokens: a call after brief reasoning, two calls, typed arguments, an answer after a result.
REPLIES = [
    {"messages": [user("What is the weather in Paris today? Use the tool.")], "tools": [WEATHER], "reasoning_effort": "low"},
    {"messages": [user("Get the weather in Paris and in Oslo, two calls at once, in celsius.")], "tools": [WEATHER], "reasoning_effort": "none"},
    {"messages": [user("List C:/src recursively, two levels deep.")], "tools": [LIST, READ], "reasoning_effort": "none"},
    {"messages": [{"role": "system", "content": "You are a coding agent. CWD: C:\\scratch"}, user("What is the colour of the day? It is in note.txt."),
                  {"role": "assistant", "content": None, "reasoning_content": "I should read note.txt.",
                   "tool_calls": [call("toolu_1_0", "Read", '{"file_path": "C:/scratch/note.txt"}')]},
                  tool("toolu_1_0", "1\tThe colour of the day is teal.\n2\t")], "tools": [READ], "reasoning_effort": "low"},
    {"messages": [user("In one short sentence: why is the sky blue?")], "reasoning_effort": "none"},
]
LIMIT = 160


def replies(server, model, template_model, out, port="8099"):
    out = Path(out)
    url = f"http://127.0.0.1:{port}"
    decode = decoder(model)
    proc, tmpl = start(server, model, template_model, port, True, out / "qwen-replies.server.log")
    done = []
    try:
        for i, body in enumerate(REPLIES):
            text = post(url + "/apply-template", body)["prompt"]
            prompt = post(url + "/tokenize", {"content": text, "parse_special": True})["tokens"]
            # The request as a client sends it, the most likely token each time: llama.cpp's server reads the reply into
            # reasoning, text and calls, and its logprobs name the tokens (the one that ends the turn is not among them).
            # With tools declared, the server holds the reply to the call format and to JSON for typed values (a grammar).
            chat = post(url + "/v1/chat/completions", dict(body, max_tokens=LIMIT, temperature=0, logprobs=True, top_logprobs=1))
            # The same prompt with no grammar: the tokens the model writes on its own, as the engine samples them.
            free = post(url + "/completion", {"prompt": prompt, "n_predict": LIMIT, "temperature": 0, "return_tokens": True, "cache_prompt": False})
            assert "error" not in free and "error" not in chat, (free, chat)
            choice = chat["choices"][0]
            tokens = [c["id"] for c in choice["logprobs"]["content"]]
            message = choice["message"]
            done.append({
                "request": body,
                "reply": [[t, decode([t]).hex()] for t in tokens],
                "finish_reason": choice["finish_reason"],  # "stop" or "tool_calls": the model ended its turn; "length": cut
                "llama.cpp": {"reasoning": message.get("reasoning_content") or "", "content": message.get("content") or "",
                              "calls": [[c["function"]["name"], c["function"]["arguments"]] for c in message.get("tool_calls") or []]},
                "free": [[t, decode([t]).hex()] for t in free["tokens"]],
                "free_ended": free["stop_type"],  # "eos" or "limit"
            })
            # What the next request keeps of this reply: the conversation with the reply as a client sends it back, rendered.
            back = {k: v for k, v in {"role": "assistant", "content": message.get("content"), "reasoning_content": message.get("reasoning_content"),
                                      "tool_calls": message.get("tool_calls")}.items() if v}
            then = [tool(c["id"], "ok") for c in message.get("tool_calls") or []] or [user("Thanks.")]
            follow = post(url + "/apply-template", dict(body, messages=body["messages"] + [back] + then))["prompt"]
            follow = post(url + "/tokenize", {"content": follow, "parse_special": True})["tokens"]
            had = prompt + tokens
            same = next((k for k, (a, b) in enumerate(zip(had, follow)) if a != b), min(len(had), len(follow)))
            print(f"reply {i}: prompt {len(prompt)} tokens (/v1/chat/completions counts {chat['usage']['prompt_tokens']}); {len(tokens)} tokens, "
                  f"{choice['finish_reason']}; the next request keeps {same - len(prompt)} of them\n  as text: {decode(tokens).decode('utf-8', 'replace')!r}\n"
                  f"  llama.cpp reads: {json.dumps(done[-1]['llama.cpp'], ensure_ascii=False)}\n"
                  f"  without the grammar: {'the same tokens' if free['tokens'] == tokens else repr(decode(free['tokens']).decode('utf-8', 'replace'))}, {free['stop_type']}")
    finally:
        proc.terminate()
        proc.wait()
    (out / "qwen-replies.json").write_text(json.dumps(done, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    for f in (out / "qwen-replies.server.log", tmpl):
        f.unlink()
    print(f"{len(done)} replies written to {out / 'qwen-replies.json'}; the server is stopped")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")
    {"letters": letters, "tekken": tekken, "texts": texts, "nemo": nemo, "prompts": prompts, "replies": replies, "show": show, "same": same}[sys.argv[1]](*sys.argv[2:])
