"""Pine Script lexer: source -> logical lines of tokens with an indent level.

Pine rules handled here:
- `//` comments (outside strings) are dropped.
- A physical line whose indent is not a multiple of 4 continues the previous line.
- Lines inside open brackets continue too.
- Blocks are indented by 4 spaces or one tab.
"""
import re
from dataclasses import dataclass


class PineSyntaxError(Exception):
    pass


@dataclass
class Tok:
    kind: str   # NUM STR COLOR NAME OP
    val: str
    line: int

    def __repr__(self):
        return f"{self.kind}:{self.val}"


@dataclass
class Line:
    indent: int        # block depth
    toks: list
    lineno: int


_TOKEN = re.compile(r"""
    (?P<WS>[ \t]+)
  | (?P<COLOR>\#[0-9A-Fa-f]{8}\b|\#[0-9A-Fa-f]{6}\b)
  | (?P<NUM>(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?)
  | (?P<STR>"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')
  | (?P<NAME>[A-Za-z_][A-Za-z_0-9]*)
  | (?P<OP>:=|\+=|-=|\*=|/=|%=|==|!=|<=|>=|=>|[-+*/%<>=?:.,()\[\]])
""", re.X)


def _strip_comment(s: str) -> str:
    out, q, i = [], None, 0
    while i < len(s):
        c = s[i]
        if q:
            out.append(c)
            if c == "\\" and i + 1 < len(s):
                out.append(s[i + 1]); i += 2; continue
            if c == q:
                q = None
        elif c in "\"'":
            q = c; out.append(c)
        elif c == "/" and s[i:i + 2] == "//":
            break
        else:
            out.append(c)
        i += 1
    return "".join(out).rstrip()


def _indent_width(s: str) -> int:
    w = 0
    for c in s:
        if c == " ":
            w += 1
        elif c == "\t":
            w += 4
        else:
            break
    return w


def tokenize_line(s: str, lineno: int) -> list:
    toks, pos = [], 0
    while pos < len(s):
        m = _TOKEN.match(s, pos)
        if not m:
            raise PineSyntaxError(f"line {lineno}: unexpected character {s[pos]!r}")
        pos = m.end()
        k = m.lastgroup
        if k != "WS":
            toks.append(Tok(k, m.group(), lineno))
    return toks


def _depth(toks) -> int:
    d = 0
    for t in toks:
        if t.kind == "OP" and t.val in "([":
            d += 1
        elif t.kind == "OP" and t.val in ")]":
            d -= 1
    return d


def _join_wrapped_strings(src: str) -> list:
    """A string literal may wrap onto indented following lines; join them (wrap = no newline)."""
    out, pending, extra = [], None, 0
    for raw in src.splitlines():
        if pending is not None:
            raw_full = pending + raw.lstrip(); extra += 1
        else:
            raw_full = raw
        if _open_quote(raw_full):
            pending = raw_full
            continue
        pending = None
        out.append(raw_full)
        out.extend([""] * extra)   # keep line numbers stable
        extra = 0
    if pending is not None:
        out.append(pending)
    return out


def _open_quote(s: str) -> bool:
    q, i = None, 0
    while i < len(s):
        c = s[i]
        if q:
            if c == "\\":
                i += 2; continue
            if c == q:
                q = None
        elif c in "\"'":
            q = c
        elif s[i:i + 2] == "//":
            return False
        i += 1
    return q is not None


def lex(src: str) -> list:
    lines: list[Line] = []
    open_depth = 0
    for n, raw in enumerate(_join_wrapped_strings(src), 1):
        raw = raw.replace(" ", " ")
        body = _strip_comment(raw)
        if not body.strip():
            continue
        w = _indent_width(body)
        toks = tokenize_line(body, n)
        if lines and (open_depth > 0 or w % 4 != 0):
            lines[-1].toks.extend(toks)
        else:
            lines.append(Line(w // 4, toks, n))
        open_depth = _depth(lines[-1].toks)
    return lines
