"""Parse & normalise -> semantic chunking -> embedding (spec 19.2 steps 2-5)."""
from __future__ import annotations

import hashlib
import html
import re
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Iterable, Protocol

import numpy as np

STOP = set("a an the and or of to in on for with is are was were be been it this that these those at by from as i you we they "
           "do does did can could should would will how what when where which who my your our their me us if then than so not no "
           "please about into over under".split())
_TOK = re.compile(r"[\w']+", re.UNICODE)


def _stem(w: str) -> str:
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def tokens(text: str) -> list[str]:
    ws = (w.lower().strip("'") for w in _TOK.findall(text))
    return [_stem(t) for t in ws if t and t not in STOP and len(t) > 1]


# ---------------------------------------------------------------------------------------------- parse
@dataclass
class Block:
    section_path: str
    location: str
    text: str
    kind: str = "text"      # text | table | list


class _Html2Text(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.out: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self._skip += 1
        elif tag in ("h1", "h2", "h3", "h4"):
            self.out.append("\n" + "#" * int(tag[1]) + " ")
        elif tag in ("p", "div", "br", "tr"):
            self.out.append("\n")
        elif tag == "li":
            self.out.append("\n- ")
        elif tag in ("td", "th"):
            self.out.append(" | ")

    def handle_endtag(self, tag):
        if tag in ("script", "style"):
            self._skip = max(0, self._skip - 1)

    def handle_data(self, data):
        if not self._skip:
            self.out.append(data)


def normalise(text: str, content_type: str) -> str:
    if content_type == "html":
        p = _Html2Text()
        p.feed(text)
        text = html.unescape("".join(p.out))
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


_HEAD = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
_PAGE = re.compile(r"^\s*(?:\[?page\s+(\d+)\]?|\f)\s*$", re.I)


def parse_blocks(text: str) -> list[Block]:
    """Split into blocks by headings; tables (pipe rows) and lists are kept intact. Tracks page markers."""
    blocks: list[Block] = []
    path: list[tuple[int, str]] = []
    page = "1"
    buf: list[str] = []
    kind = "text"

    def flush():
        nonlocal buf, kind
        body = "\n".join(buf).strip()
        if body:
            blocks.append(Block(" > ".join(t for _, t in path) or "(document)", f"page {page}", body, kind))
        buf, kind = [], "text"

    for line in text.split("\n"):
        m = _HEAD.match(line)
        if m:
            flush()
            lvl = len(m.group(1))
            while path and path[-1][0] >= lvl:
                path.pop()
            path.append((lvl, m.group(2)))
            continue
        pm = _PAGE.match(line)
        if pm:
            flush()
            page = pm.group(1) or str(int(page) + 1)
            continue
        if line.strip().startswith("|"):
            if kind != "table":
                flush()
                kind = "table"
        elif kind == "table" and line.strip():
            flush()
        if not line.strip() and kind == "table":
            flush()
            continue
        buf.append(line)
    flush()
    return blocks


# ---------------------------------------------------------------------------------------------- chunk
def chunk_blocks(blocks: Iterable[Block], max_words: int = 180, overlap_words: int = 30) -> list[Block]:
    """Heading-aware chunking: never merges across headings; long sections split on paragraph/line boundaries
    with overlap; tables split by rows with the header repeated."""
    out: list[Block] = []
    for b in blocks:
        words = b.text.split()
        if len(words) <= max_words:
            out.append(b)
            continue
        if b.kind == "table":
            rows = b.text.split("\n")
            header, body = rows[:2], rows[2:]
            cur: list[str] = []
            for r in body:
                if len(" ".join(header + cur + [r]).split()) > max_words and cur:
                    out.append(Block(b.section_path, b.location, "\n".join(header + cur), "table"))
                    cur = []
                cur.append(r)
            if cur:
                out.append(Block(b.section_path, b.location, "\n".join(header + cur), "table"))
            continue
        units = [u for u in re.split(r"\n+|(?<=[.!?])\s+", b.text) if u.strip()]
        cur_units: list[str] = []
        for u in units:
            if len(" ".join(cur_units + [u]).split()) > max_words and cur_units:
                out.append(Block(b.section_path, b.location, "\n".join(cur_units), b.kind))
                tail: list[str] = []
                for prev in reversed(cur_units):               # overlap: carry trailing units up to overlap_words
                    if len(" ".join([prev] + tail).split()) > overlap_words:
                        break
                    tail.insert(0, prev)
                cur_units = tail
            cur_units.append(u)
        if cur_units:
            out.append(Block(b.section_path, b.location, "\n".join(cur_units), b.kind))
    return out


# ---------------------------------------------------------------------------------------------- embed
class Embedder(Protocol):
    id: str
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray: ...


class HashingEmbedder:
    """Deterministic, dependency-free signed feature hashing of unigrams+bigrams (L2-normalised).

    A production deployment can swap in a semantic embedding model behind the same interface; retrieval relevance
    improves, access control does not depend on it.
    """

    id = "hashing-v1-512"
    dim = 512

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            toks = tokens(t)
            feats = [(w, 1.0) for w in toks] + [(f"{a}_{b}", 0.5) for a, b in zip(toks, toks[1:])]
            for f, wgt in feats:
                h = int(hashlib.md5(f.encode()).hexdigest(), 16)
                out[i, h % self.dim] += wgt * (1.0 if (h >> 100) & 1 else -1.0)
            n = np.linalg.norm(out[i])
            if n > 0:
                out[i] /= n
        return out


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()
