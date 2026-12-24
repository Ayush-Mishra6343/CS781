"""Read huge JSON array files one object at a time.

The course data files are single JSON arrays (the Phase 4 and 5 training files
are 300-740 MB). json.load needs several times the file size in memory just to
look at the first few records; this streams them instead.
"""

import json
from typing import Iterator


def iter_json_array(path, chunk_chars: int = 1 << 20) -> Iterator[dict]:
    """Yield the objects of a JSON array one at a time.

    train.json is about 740 MB; json.load would need several GB of memory just
    to read the first few cases. This reads 1 MB at a time instead.
    """
    decoder = json.JSONDecoder()
    with open(path, "r", encoding="utf-8") as f:
        buf = f.read(chunk_chars)
        pos = buf.find("[")
        if pos < 0:
            raise ValueError(f"{path}: expected a JSON array")
        pos += 1
        while True:
            # Skip whitespace and the commas between objects.
            while True:
                while pos < len(buf) and buf[pos] in " \t\r\n,":
                    pos += 1
                if pos < len(buf):
                    break
                more = f.read(chunk_chars)
                if not more:
                    return
                buf, pos = more, 0
            if buf[pos] == "]":
                return
            try:
                obj, end = decoder.raw_decode(buf, pos)
            except json.JSONDecodeError:
                # The object runs past the end of the buffer: read more and retry.
                more = f.read(chunk_chars)
                if not more:
                    raise
                buf, pos = buf[pos:] + more, 0
                continue
            yield obj
            pos = end
