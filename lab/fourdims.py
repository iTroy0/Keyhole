"""Writes a GGUF file again with four dimensions for every tensor, as llama.cpp's own writer does since 15 December 2026
(its commit 70c67e1c, ggml/src/gguf.cpp), a 1 for each that a tensor does not have. The settings and the data stay as they are.

    python -I lab/fourdims.py FROM.gguf TO.gguf

A split model's files are written one by one, under their own names in another folder. For the check that the engine takes both
forms for the same file (results/files.md, "Files in llama.cpp's newer form")."""
import struct
import sys

SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}  # bytes of a value, by its GGUF type
STRING, ARRAY = 8, 9


def main(source, target):
    f = open(source, "rb")
    u32 = lambda: struct.unpack("<I", f.read(4))[0]
    u64 = lambda: struct.unpack("<Q", f.read(8))[0]
    text = lambda: f.read(u64())

    def value(typ):
        if typ == STRING:
            return text()
        if typ == ARRAY:
            inner, n = u32(), u64()
            if inner == STRING:
                for _ in range(n):
                    text()
            else:
                f.seek(SIZES[inner] * n, 1)
            return None
        return f.read(SIZES[typ])

    assert f.read(4) == b"GGUF", "not a GGUF file"
    _version, n_tensors, n_settings, align = u32(), u64(), u64(), 32
    for _ in range(n_settings):
        key = text()
        held = value(u32())
        if key == b"general.alignment":
            align = struct.unpack("<I", held)[0]
    settings_end, tensors = f.tell(), []
    for _ in range(n_tensors):
        name = text()
        dims = [u64() for _ in range(u32())]
        tensors.append((name, dims, u32(), u64()))
    data = -(-f.tell() // align) * align
    f.seek(0)
    with open(target, "wb") as out:
        out.write(f.read(settings_end))
        for name, dims, typ, offset in tensors:
            dims += [1] * (4 - len(dims))
            out.write(struct.pack("<Q", len(name)) + name + struct.pack("<I4QIQ", 4, *dims, typ, offset))
        out.write(b"\0" * (-out.tell() % align))
        header = out.tell()
        f.seek(data)
        while block := f.read(64 << 20):
            out.write(block)
        print(f"{target}: {n_tensors} tensors, a header of {header} bytes for {data}, {out.tell() - header} bytes of data")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
