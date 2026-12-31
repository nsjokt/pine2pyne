"""Pine Script parser: logical lines -> AST (plain dataclasses)."""
from dataclasses import dataclass, field
from typing import Any

from .lexer import Tok, Line, PineSyntaxError, lex

# ---------------------------------------------------------------- AST
@dataclass
class Num: v: str
@dataclass
class Str: v: str            # decoded python value
@dataclass
class ColorLit: hex: str
@dataclass
class Name: id: str
@dataclass
class Attr:
    obj: Any
    attr: str
@dataclass
class Index:
    obj: Any
    idx: Any
@dataclass
class Call:
    func: Any
    args: list
    kwargs: list              # [(name, expr)]
    generic: list = field(default_factory=list)   # type args of f<T>()
@dataclass
class BinOp:
    op: str
    l: Any
    r: Any
@dataclass
class Unary:
    op: str
    e: Any
@dataclass
class Ternary:
    c: Any
    a: Any
    b: Any
@dataclass
class TupleLit: items: list

@dataclass
class TypeRef:
    name: str                 # float, array, map, MyType, chart.point ...
    args: list = field(default_factory=list)


# statements
@dataclass
class Decl:                   # [var|varip] [type] name = value
    name: str
    value: Any
    mode: str = ""            # '', 'var', 'varip'
    type: Any = None
    line: int = 0
@dataclass
class TupleDecl:
    names: list
    value: Any
    line: int = 0
@dataclass
class Assign:                 # target := value  /  target op= value
    target: Any
    value: Any
    op: str = ":="
    line: int = 0
@dataclass
class ExprStmt:
    e: Any
    line: int = 0
@dataclass
class If:
    cond: Any
    body: list
    orelse: list = field(default_factory=list)   # list of stmts (may hold a nested If)
    line: int = 0
@dataclass
class ForRange:
    var: str
    start: Any
    end: Any
    step: Any
    body: list
    line: int = 0
@dataclass
class ForIn:
    names: list               # [x] or [i, x]
    iter: Any
    body: list
    line: int = 0
@dataclass
class While:
    cond: Any
    body: list
    line: int = 0
@dataclass
class Switch:
    subject: Any
    cases: list               # [(cond or None for default, body list)]
    line: int = 0
@dataclass
class Break: line: int = 0
@dataclass
class Continue: line: int = 0
@dataclass
class Param:
    name: str
    type: Any = None
    default: Any = None
@dataclass
class FuncDef:
    name: str
    params: list
    body: list
    method: bool = False
    line: int = 0
@dataclass
class TypeDef:
    name: str
    fields: list              # [(name, TypeRef, default)]
    line: int = 0
@dataclass
class EnumDef:
    name: str
    members: list             # [(name, title or None)]
    line: int = 0
@dataclass
class Import:
    path: str
    alias: str
    line: int = 0
@dataclass
class StructExpr:             # if/switch/for/while used as a value
    stmt: Any


QUALIFIERS = {"series", "simple", "const", "input"}
BASE_TYPES = {"int", "float", "bool", "string", "color", "line", "label", "box", "table",
              "linefill", "polyline", "array", "matrix", "map", "chart"}


def _decode_str(s: str) -> str:
    body = s[1:-1]
    out, i = [], 0
    esc = {"n": "\n", "t": "\t", "\\": "\\", "'": "'", '"': '"', "r": "\r"}
    while i < len(body):
        c = body[i]
        if c == "\\" and i + 1 < len(body):
            nxt = body[i + 1]
            if nxt == "u" and i + 5 < len(body) + 1:
                try:
                    out.append(chr(int(body[i + 2:i + 6], 16))); i += 6; continue
                except ValueError:
                    pass
            out.append(esc.get(nxt, "\\" + nxt)); i += 2; continue
        out.append(c); i += 1
    return "".join(out)


class _Toks:
    def __init__(self, toks, lineno):
        self.t, self.i, self.lineno = toks, 0, lineno

    def peek(self, k=0):
        j = self.i + k
        return self.t[j] if j < len(self.t) else None

    def at(self, val, k=0):
        p = self.peek(k)
        return p is not None and p.val == val and p.kind in ("OP", "NAME")

    def next(self):
        tok = self.peek()
        if tok is None:
            raise PineSyntaxError(f"line {self.lineno}: unexpected end of line")
        self.i += 1
        return tok

    def expect(self, val):
        tok = self.next()
        if tok.val != val:
            raise PineSyntaxError(f"line {self.lineno}: expected {val!r}, got {tok.val!r}")
        return tok

    def done(self):
        return self.i >= len(self.t)


# ---------------------------------------------------------------- expressions
BINARY = [("or",), ("and",), ("==", "!="), ("<", ">", "<=", ">="), ("+", "-"), ("*", "/", "%")]


def parse_type(ts: _Toks) -> TypeRef:
    while ts.peek() and ts.peek().val in QUALIFIERS:
        ts.next()
    name = ts.next().val
    while ts.at("."):
        ts.next(); name += "." + ts.next().val
    args = []
    if ts.at("<"):
        ts.next()
        args.append(parse_type(ts))
        while ts.at(","):
            ts.next(); args.append(parse_type(ts))
        ts.expect(">")
    if ts.at("[") and ts.at("]", 1):
        ts.next(); ts.next()
        return TypeRef("array", [TypeRef(name, args)])
    return TypeRef(name, args)


def _try_generic(ts: _Toks):
    """At '<' after a callee name: parse `<T, ...>(` if it is a generic call, else None."""
    save = ts.i
    try:
        ts.expect("<")
        args = [parse_type(ts)]
        while ts.at(","):
            ts.next(); args.append(parse_type(ts))
        ts.expect(">")
        if ts.at("("):
            return args
    except PineSyntaxError:
        pass
    ts.i = save
    return None


def parse_expr(ts: _Toks):
    c = parse_bin(ts, 0)
    if ts.at("?"):
        ts.next()
        a = parse_expr(ts)
        ts.expect(":")
        b = parse_expr(ts)
        return Ternary(c, a, b)
    return c


def parse_bin(ts, lvl):
    if lvl == len(BINARY):
        return parse_unary(ts)
    left = parse_bin(ts, lvl + 1)
    while ts.peek() and ts.peek().val in BINARY[lvl] and ts.peek().kind in ("OP", "NAME"):
        op = ts.next().val
        left = BinOp(op, left, parse_bin(ts, lvl + 1))
    return left


def parse_unary(ts):
    if ts.at("not"):
        ts.next(); return Unary("not", parse_unary(ts))
    if ts.at("-") or ts.at("+"):
        op = ts.next().val
        return Unary(op, parse_unary(ts))
    return parse_postfix(ts)


def parse_args(ts):
    args, kwargs = [], []
    ts.expect("(")
    while not ts.at(")"):
        if ts.peek().kind == "NAME" and ts.at("=", 1):
            k = ts.next().val; ts.next()
            kwargs.append((k, parse_expr(ts)))
        else:
            args.append(parse_expr(ts))
        if ts.at(","):
            ts.next()
        elif not ts.at(")"):
            raise PineSyntaxError(f"line {ts.lineno}: expected ',' or ')' in call")
    ts.expect(")")
    return args, kwargs


def parse_postfix(ts):
    e = parse_atom(ts)
    while True:
        if ts.at("."):
            ts.next(); e = Attr(e, ts.next().val)
        elif ts.at("("):
            a, k = parse_args(ts); e = Call(e, a, k)
        elif ts.at("[") :
            ts.next(); idx = parse_expr(ts); ts.expect("]"); e = Index(e, idx)
        elif ts.at("<") and isinstance(e, (Name, Attr)):
            g = _try_generic(ts)
            if g is None:
                break
            a, k = parse_args(ts); e = Call(e, a, k, g)
        else:
            break
    return e


def parse_atom(ts):
    tok = ts.next()
    if tok.kind == "NUM":
        return Num(tok.val)
    if tok.kind == "STR":
        return Str(_decode_str(tok.val))
    if tok.kind == "COLOR":
        return ColorLit(tok.val)
    if tok.kind == "NAME":
        return Name(tok.val)
    if tok.val == "(":
        e = parse_expr(ts); ts.expect(")"); return e
    if tok.val == "[":
        items = []
        while not ts.at("]"):
            items.append(parse_expr(ts))
            if ts.at(","):
                ts.next()
        ts.expect("]")
        return TupleLit(items)
    raise PineSyntaxError(f"line {tok.line}: unexpected token {tok.val!r}")


# ---------------------------------------------------------------- statements
STRUCT_KW = {"if", "switch", "for", "while"}


class Parser:
    def __init__(self, lines):
        self.lines, self.i = lines, 0

    def block(self, depth):
        out = []
        while self.i < len(self.lines) and self.lines[self.i].indent >= depth:
            ln = self.lines[self.i]
            if ln.indent > depth:
                raise PineSyntaxError(f"line {ln.lineno}: unexpected indent")
            s = self.stmt(depth)
            out.extend(s.stmts) if isinstance(s, _Multi) else out.append(s)
        return out

    def body(self, depth):
        """Indented body of a compound statement at `depth`."""
        if self.i < len(self.lines) and self.lines[self.i].indent > depth:
            return self.block(depth + 1)
        return []

    def stmt(self, depth):
        ln = self.lines[self.i]
        ts = _Toks(ln.toks, ln.lineno)
        self.i += 1
        while ts.peek() and ts.peek().val == "export" and ts.peek().kind == "NAME":
            ts.next()
        p = ts.peek()
        kw = p.val if p.kind == "NAME" else None

        if kw == "import":
            ts.next()
            path = ""
            while not ts.done() and not ts.at("as"):
                path += ts.next().val
            alias = path.split("/")[1] if "/" in path else path
            if ts.at("as"):
                ts.next(); alias = ts.next().val
            return Import(path, alias, ln.lineno)
        if kw == "type" and ts.peek(1) and ts.peek(1).kind == "NAME" and ts.peek(2) is None:
            ts.next(); name = ts.next().val
            fields = []
            for f in self.body(depth):
                if isinstance(f, Decl):
                    fields.append((f.name, f.type, f.value))
                elif isinstance(f, ExprStmt) and isinstance(f.e, Name):
                    fields.append((f.e.id, None, None))
                elif isinstance(f, _FieldNoDefault):
                    fields.append((f.name, f.type, None))
                else:
                    raise PineSyntaxError(f"line {ln.lineno}: bad field in type {name}")
            return TypeDef(name, fields, ln.lineno)
        if kw == "enum" and ts.peek(1) and ts.peek(2) is None:
            ts.next(); name = ts.next().val
            members = []
            for f in self.body(depth):
                if isinstance(f, Decl):
                    members.append((f.name, f.value.v if isinstance(f.value, Str) else None))
                elif isinstance(f, ExprStmt) and isinstance(f.e, Name):
                    members.append((f.e.id, None))
            return EnumDef(name, members, ln.lineno)
        if kw == "method" and ts.peek(1) and ts.peek(1).kind == "NAME" and ts.at("(", 2):
            ts.next()
            return self.funcdef(ts, depth, ln, method=True)
        if kw in STRUCT_KW:
            return self.struct(ts, depth, ln)
        if kw == "break":
            return Break(ln.lineno)
        if kw == "continue":
            return Continue(ln.lineno)
        if self._is_funcdef(ts):
            return self.funcdef(ts, depth, ln)
        parts = _split_top_commas(ts.t)
        if len(parts) > 1:   # `a = 1, b = 2` / `x.f(), y.g()` — several statements on one line
            return _Multi([self.simple(_Toks(p, ln.lineno), depth, ln) for p in parts])
        if len(parts[0]) != len(ts.t) - ts.i:
            ts = _Toks(parts[0], ln.lineno)
        return self.simple(ts, depth, ln)

    # -- compound
    def struct(self, ts, depth, ln):
        kw = ts.next().val
        if kw == "if":
            cond = parse_expr(ts)
            node = If(cond, self.body(depth), [], ln.lineno)
            if self.i < len(self.lines) and self.lines[self.i].indent == depth:
                nts = _Toks(self.lines[self.i].toks, self.lines[self.i].lineno)
                if nts.at("else"):
                    eln = self.lines[self.i]
                    self.i += 1
                    nts.next()
                    if nts.at("if"):
                        node.orelse = [self.struct(nts, depth, eln)]
                    else:
                        node.orelse = self.body(depth)
            return node
        if kw == "while":
            cond = parse_expr(ts)
            return While(cond, self.body(depth), ln.lineno)
        if kw == "for":
            if ts.at("["):
                ts.next(); names = [ts.next().val]
                while ts.at(","):
                    ts.next(); names.append(ts.next().val)
                ts.expect("]"); ts.expect("in")
                return ForIn(names, parse_expr(ts), self.body(depth), ln.lineno)
            var = ts.next().val
            if ts.at("in"):
                ts.next()
                return ForIn([var], parse_expr(ts), self.body(depth), ln.lineno)
            ts.expect("=")
            start = parse_expr_until(ts, "to")
            ts.expect("to")
            end = parse_expr_until(ts, "by")
            step = None
            if ts.at("by"):
                ts.next(); step = parse_expr(ts)
            return ForRange(var, start, end, step, self.body(depth), ln.lineno)
        if kw == "switch":
            subject = None if ts.done() else parse_expr(ts)
            cases = []
            while self.i < len(self.lines) and self.lines[self.i].indent == depth + 1:
                cl = self.lines[self.i]
                cts = _Toks(cl.toks, cl.lineno)
                self.i += 1
                cond = None
                if not cts.at("=>"):
                    cond = parse_expr(cts)
                cts.expect("=>")
                if cts.done():
                    body = self.body(depth + 1)
                else:
                    body = _flat(self.rest_as_stmt(cts, depth + 1, cl))
                cases.append((cond, body))
            return Switch(subject, cases, ln.lineno)
        raise PineSyntaxError(f"line {ln.lineno}: unknown statement {kw}")

    def rest_as_stmt(self, ts, depth, ln):
        """Remainder of a line parsed as a statement (switch arm, single-line function body)."""
        sub = _Toks(ts.t[ts.i:], ln.lineno)
        if sub.peek() and sub.peek().val in STRUCT_KW:
            return self.struct(sub, depth, ln)
        parts = _split_top_commas(sub.t)
        if len(parts) > 1:   # wrapped body: several statements joined by commas
            return _Multi([self.simple(_Toks(p, ln.lineno), depth, ln) for p in parts])
        return self.simple(_Toks(parts[0], ln.lineno), depth, ln)

    # -- functions
    def _is_funcdef(self, ts):
        if not (ts.peek() and ts.peek().kind == "NAME" and ts.at("(", 1)):
            return False
        d, j = 0, 1
        while ts.peek(j):
            v = ts.peek(j).val
            if v == "(":
                d += 1
            elif v == ")":
                d -= 1
                if d == 0:
                    return ts.at("=>", j + 1)
            j += 1
        return False

    def funcdef(self, ts, depth, ln, method=False):
        name = ts.next().val
        ts.expect("(")
        params = []
        while not ts.at(")"):
            toks = []
            d = 0
            while not (d == 0 and (ts.at(",") or ts.at(")"))):
                tk = ts.next()
                d += tk.val in "([<" and tk.kind == "OP"
                d -= tk.val in ")]>" and tk.kind == "OP"
                toks.append(tk)
            if ts.at(","):
                ts.next()
            if toks:   # tolerate a trailing comma
                params.append(_parse_param(toks, ln.lineno))
        ts.expect(")"); ts.expect("=>")
        if ts.done():
            body = self.body(depth)
        else:
            body = _flat(self.rest_as_stmt(ts, depth, ln))
        return FuncDef(name, params, body, method, ln.lineno)

    # -- simple statements
    def simple(self, ts, depth, ln):
        # tuple declaration  [a, b] = expr
        if ts.at("[") and self._tuple_decl(ts):
            ts.next(); names = [ts.next().val]
            while ts.at(","):
                ts.next(); names.append(ts.next().val)
            ts.expect("]"); ts.expect("=")
            return TupleDecl(names, self.value(ts, depth, ln), ln.lineno)
        # declaration with optional var/varip and type
        save = ts.i
        mode = ""
        if ts.peek().val in ("var", "varip") and ts.peek(1) and ts.peek(1).kind == "NAME":
            mode = ts.next().val
        decl = self._try_decl(ts)
        if decl:
            typ, name = decl
            if ts.done():   # field without default (inside `type`)
                return _FieldNoDefault(name, typ)
            ts.expect("=")
            return Decl(name, self.value(ts, depth, ln), mode, typ, ln.lineno)
        ts.i = save
        target = parse_expr(ts)
        if ts.done():
            return ExprStmt(target, ln.lineno)
        op = ts.next().val
        if op not in (":=", "+=", "-=", "*=", "/=", "%="):
            raise PineSyntaxError(f"line {ln.lineno}: unexpected {op!r}")
        return Assign(target, self.value(ts, depth, ln), op, ln.lineno)

    def value(self, ts, depth, ln):
        if ts.peek() and ts.peek().val in STRUCT_KW and ts.peek().kind == "NAME":
            return StructExpr(self.struct(ts, depth, ln))
        e = parse_expr(ts)
        if not ts.done():
            raise PineSyntaxError(f"line {ln.lineno}: trailing tokens after expression: {ts.peek().val!r}")
        return e

    def _tuple_decl(self, ts):
        j, d = 0, 0
        while ts.peek(j):
            v = ts.peek(j).val
            d += v == "["; d -= v == "]"
            if d == 0:
                return ts.at("=", j + 1)
            j += 1
        return False

    def _try_decl(self, ts):
        """`[type] name` followed by '=' or end (field). Returns (type, name) or None."""
        save = ts.i
        p = ts.peek()
        if p is None or p.kind != "NAME":
            return None
        # untyped: name =
        if ts.at("=", 1) and not ts.at("==", 1):
            ts.next()
            return (None, p.val)
        try:
            typ = parse_type(ts)
            nm = ts.peek()
            if nm and nm.kind == "NAME" and (ts.at("=", 1) or ts.peek(1) is None):
                ts.next()
                return (typ, nm.val)
        except PineSyntaxError:
            pass
        ts.i = save
        return None


@dataclass
class _Multi:
    stmts: list


def _flat(s):
    return s.stmts if isinstance(s, _Multi) else [s]


GENERIC_HEADS = {"map", "array", "matrix", "new"}


def _split_top_commas(toks):
    parts, cur, d, g = [], [], 0, 0
    prev = None
    for t in toks:
        if t.kind == "OP" and t.val in "([":
            d += 1
        elif t.kind == "OP" and t.val in ")]":
            d -= 1
        elif t.kind == "OP" and t.val == "<" and prev is not None and prev.val in GENERIC_HEADS:
            g += 1     # generic type args: map<string, float>
        elif t.kind == "OP" and t.val == ">" and g > 0:
            g -= 1
        if d == 0 and g == 0 and t.kind == "OP" and t.val == ",":
            parts.append(cur); cur = []
        else:
            cur.append(t)
        prev = t
    parts.append(cur)
    while len(parts) > 1 and not parts[-1]:   # trailing comma ends the statement
        parts.pop()
    return parts if all(parts) else [toks]


@dataclass
class _FieldNoDefault:
    name: str
    type: Any


def _parse_param(toks, lineno):
    ts = _Toks(toks, lineno)
    default = None
    eq = next((k for k, t in enumerate(toks) if t.val == "="), None)
    head = toks if eq is None else toks[:eq]
    if eq is not None:
        default = parse_expr(_Toks(toks[eq + 1:], lineno))
    hts = _Toks(head, lineno)
    while hts.peek() and hts.peek().val in QUALIFIERS and len(hts.t) - hts.i > 1:   # a param may be named `input`
        hts.next()
    rest = hts.t[hts.i:]
    if len(rest) == 1:
        return Param(rest[0].val, None, default)
    name = rest[-1].val
    typ = parse_type(_Toks(rest[:-1], lineno))
    return Param(name, typ, default)


def parse_expr_until(ts, stop):
    sub_end = ts.i
    d = 0
    while sub_end < len(ts.t):
        v = ts.t[sub_end].val
        d += v in "(["; d -= v in ")]"
        if d == 0 and v == stop and ts.t[sub_end].kind == "NAME":
            break
        sub_end += 1
    sub = _Toks(ts.t[ts.i:sub_end], ts.lineno)
    e = parse_expr(sub)
    ts.i = sub_end
    return e


def parse(src: str):
    lines = lex(src)
    p = Parser(lines)
    return p.block(0)
