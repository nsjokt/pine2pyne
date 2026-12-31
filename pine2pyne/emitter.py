"""AST -> Pyne code (PyneCore's Python dialect)."""
import keyword
import os

from .parser import *  # noqa: F401,F403  (AST node classes)
from .parser import parse

import pynecore.lib as _lib

_LIB_DIR = os.path.dirname(_lib.__file__)
LIB_NAMES = {n for n in dir(_lib) if not n.startswith("_")} | {
    f[:-3] for f in os.listdir(_LIB_DIR) if f.endswith(".py") and not f.startswith("_")
} | {d for d in os.listdir(_LIB_DIR) if os.path.isdir(os.path.join(_LIB_DIR, d)) and not d.startswith("_")}
LIB_NAMES -= {"Any", "TYPE_CHECKING", "TypeAlias", "TypeVar", "overload"}

# Pine namespace -> pynecore lib name
NS_RENAME = {"str": "string"}
# Pine builtin namespaces/consts that are attribute roots, never method receivers
NAMESPACES = LIB_NAMES | {"str", "strategy", "request", "chart", "ticker", "earnings", "dividends",
                          "splits", "adjustment", "barmerge", "currency", "order", "location",
                          "shape", "size", "plot", "hline", "position", "text", "format", "scale",
                          "dayofweek", "session", "timeframe", "syminfo", "barstate", "math", "ta",
                          "array", "map", "matrix", "line", "label", "box", "table", "linefill",
                          "polyline", "color", "input", "runtime", "log", "alert", "display",
                          "extend", "font", "xloc", "yloc"}

PRIM = {"int": "int", "float": "float", "bool": "bool", "string": "str", "color": "Color",
        "line": "Line", "label": "Label", "box": "Box", "table": "Table", "linefill": "LineFill",
        "polyline": "Polyline", "chart.point": "ChartPoint"}
TYPE_IMPORTS = {"Color", "Line", "Label", "Box", "Table", "LineFill", "Polyline", "ChartPoint", "Matrix"}
ARRAY_NEW = {"float", "int", "bool", "string", "color", "line", "label", "box", "table", "linefill"}

RESERVED = set(keyword.kwlist) | {"range", "enumerate", "main", "script", "Series", "Persistent",
                                  "IBPersistent", "PersistentSeries", "IBPersistentSeries", "Color",
                                  "udt", "method", "method_call", "Enum", "NA", "print", "list",
                                  "dict", "len", "isinstance", "super", "object", "None", "True", "False"}


class ConvertError(Exception):
    pass


# variables/params named like a Pine namespace (`array`, `color`, `line`): renamed per conversion
_SHADOW: set = set()
import types as _types
NS_MODULES = {n for n in NAMESPACES if isinstance(getattr(_lib, n, None), _types.ModuleType)} | \
             {"str", "strategy", "request", "chart", "ticker", "array", "map", "matrix", "line", "label", "box", "table",
              "color", "math", "ta", "input", "linefill", "polyline", "timeframe", "syminfo", "barstate"}


def _safe(name: str) -> str:
    if name in _SHADOW:
        return name + "_v"
    if name in RESERVED or keyword.iskeyword(name):
        return name + "_"
    if name.startswith("__") and name.endswith("__") and not name.startswith("__input_"):
        return "u" + name
    return name


def _hex_to_color(h: str) -> str:
    return f'Color("{h}")'


def _walk(node):
    """Yield every AST node below (and including) node."""
    if isinstance(node, list):
        for x in node:
            yield from _walk(x)
        return
    if isinstance(node, tuple):
        for x in node:
            yield from _walk(x)
        return
    if not hasattr(node, "__dataclass_fields__"):
        return
    yield node
    for f in node.__dataclass_fields__:
        yield from _walk(getattr(node, f))


def _assigned_names(stmts):
    out = set()
    for n in _walk(stmts):
        if isinstance(n, Decl):
            out.add(n.name)
        elif isinstance(n, TupleDecl):
            out.update(n.names)
        elif isinstance(n, (ForRange,)):
            out.add(n.var)
        elif isinstance(n, ForIn):
            out.update(n.names)
    return out


class Emitter:
    def __init__(self, tree):
        self.tree = tree
        self.out = []
        self.used = set()            # lib names referenced
        self.types_used = set()      # pynecore.types names
        self.need = set()            # Series / Persistent ...
        self.udts = {n.name for n in tree if isinstance(n, TypeDef)}
        self.enums = {n.name for n in tree if isinstance(n, EnumDef)}
        self.imports = {n.alias for n in tree if isinstance(n, Import)}
        self.methods = {n.name for n in _walk(tree) if isinstance(n, FuncDef) and n.method}
        self.funcs = {n.name for n in tree if isinstance(n, FuncDef) and not n.method}
        self.series = self._history_names(tree)
        self.tmp = 0
        self.var_types = {}          # name -> TypeRef (best effort)
        self.declared_all = set()
        self._fn_series = set()
        self.version = 6
        self.guessed = {}
        self.fdefs = {n.name: n for n in _walk(tree) if isinstance(n, FuncDef)}
        import collections
        _n = collections.Counter(n.name for n in _walk(tree) if isinstance(n, FuncDef))
        self.overloaded = {k for k, v in _n.items() if v > 1}   # Pine overloads by parameter type
        self.returns_this = _methods_returning_this(tree, self.udts)
        # top-level names bound once to a const int expression (no var, no :=, no type other than int)
        reassigned = {n.target if isinstance(n.target, str) else n.target.id for n in _walk(tree)
                      if isinstance(n, Assign) and isinstance(n.target, (str, Name))}
        counts = collections.Counter(n.name for n in _walk(tree) if isinstance(n, Decl))
        self.const_ints = set()
        for st in tree:
            if isinstance(st, Decl) and not st.mode and counts[st.name] == 1 and st.name not in reassigned \
                    and (st.type is None or getattr(st.type, "name", "") == "int") and self._const_int(st.value):
                self.const_ints.add(st.name)
        self.method_params = collections.defaultdict(list)   # method name -> param name lists, per overload
        for n in _walk(tree):
            if isinstance(n, FuncDef) and n.method:
                self.method_params[n.name].append([p.name for p in n.params])
        self.fn_returns = {}
        # Pine keeps functions apart from variables and namespaces; Python does not
        clash = _assigned_names(tree) | NAMESPACES | self.udts | self.enums   # Pine: types are their own namespace
        self.fn_rename = {n: n + "_fn" for n in self.funcs | self.methods if n in clash}

    # ---------------------------------------------------------- analysis
    @staticmethod
    def _history_names(tree):
        names = set()
        for n in _walk(tree):
            if isinstance(n, Index) and isinstance(n.obj, Name):
                names.add(n.obj.id)
        return names

    # ---------------------------------------------------------- expressions
    def expr(self, e, pre):
        """Return python source for e; hoisted statements go into `pre`."""
        t = type(e)
        if t is Num:
            v = e.v
            if v.isdigit():
                return str(int(v))   # Pine allows 007, Python does not
            return "0" + v if v.startswith(".") else v
        if t is Str:
            return repr(e.v)
        if t is ColorLit:
            self.types_used.add("Color")
            return _hex_to_color(e.hex)
        if t is Name:
            i = e.id
            if i == "na":
                self.used.add("na"); return "na"
            if i == "true":
                return "True"
            if i == "false":
                return "False"
            if i in NS_RENAME:
                self.used.add(NS_RENAME[i]); return NS_RENAME[i]
            if i in LIB_NAMES and i not in self.declared_all:
                self.used.add(i)
            return _safe(i)
        if t is Attr:
            if isinstance(e.obj, Name) and e.obj.id in _SHADOW and e.obj.id in NS_MODULES:
                ns = NS_RENAME.get(e.obj.id, e.obj.id)   # the namespace, not the same-named variable
                self.used.add(ns)
                return f"{ns}.{_safe_attr(e.attr)}"
            return f"{self.expr(e.obj, pre)}.{_safe_attr(e.attr)}"
        if t is Index:
            if isinstance(e.obj, Name) or (isinstance(e.obj, Attr) and _is_ns_root(e.obj, self)):
                return f"{self.expr(e.obj, pre)}[{self.expr(e.idx, pre)}]"
            # history of an expression: hoist into a Series temp
            tmp = self.newtmp()
            self.need.add("Series")
            pre.append(f"{tmp}: Series[float] = {self.expr(e.obj, pre)}")
            return f"{tmp}[{self.expr(e.idx, pre)}]"
        if t is Call:
            return self.call(e, pre)
        if t is BinOp:
            op = e.op
            if op in ("and", "or") and self.version < 6:
                # Pine v4/v5 evaluate both operands every bar (v6 made them lazy): pre-evaluate calls
                left = self.expr(e.l, pre)
                right = self.expr(_hoist_calls(e.r, self, pre), pre)
                return f"({left} {op} {right})"
            if op in ("and", "or"):
                # v6 is lazy, but PyneCore gives a top-level function called only on some bars its own close[i]
                # history (TV: chart history). Calling a stateless one every bar is invisible except for that.
                left = self.expr(e.l, pre)
                right = self.expr(_hoist_calls(e.r, self, pre, self._builtin_history_call), pre)
                return f"({left} {op} {right})"
            if op == "/" and self.version < 6 and self._const_int(e.l) and self._const_int(e.r):
                # v4/v5: two const ints divide as integers (TV: 10/3 = 3); v6 is always fractional
                return f"int({self.expr(e.l, pre)} / {self.expr(e.r, pre)})"
            return f"({self.expr(e.l, pre)} {op} {self.expr(e.r, pre)})"
        if t is Unary:
            return f"({e.op} {self.expr(e.e, pre)})" if e.op == "not" else f"({e.op}{self.expr(e.e, pre)})"
        if t is Ternary:
            return f"({self.expr(e.a, pre)} if {self.expr(e.c, pre)} else {self.expr(e.b, pre)})"
        if t is TupleLit:
            return "[" + ", ".join(self.expr(x, pre) for x in e.items) + "]"
        if t is StructExpr:
            raise ConvertError("structured expression in unsupported position")
        raise ConvertError(f"cannot emit {t.__name__}")

    def _builtin_history_call(self, c):
        fn = self.fdefs.get(c.func.id) if isinstance(c.func, Name) else None
        return fn is not None and bool(_history_only(fn, self.fdefs))

    def newtmp(self):
        self.tmp += 1
        return f"_t{self.tmp}"

    def _exit_kwargs_v5(self, kw, pre):
        """v4/v5 strategy.exit: an absolute level that is not na REPLACES its tick offset (Pine reference:
        "'limit' is used instead of 'profit', if its value is not 'NaN'"); PyneCore's runtime keeps both
        (v6: whichever is reached first). The absolute value is hoisted so it is evaluated once.
        shortcut: keyword arguments only; a positional profit/limit pair keeps v6 meaning."""
        out, hoisted = [], {}
        for tick, absolute in _EXIT_PAIRS:
            if tick in kw and absolute in kw:
                t = self.newtmp()
                pre.append(f"{t} = {self.expr(kw[absolute], pre)}")
                hoisted[absolute], hoisted[tick] = t, t
        self.used.add("na")
        for k, v in kw.items():
            if k in hoisted and k in dict(_EXIT_PAIRS).values():
                out.append(f"{k}={hoisted[k]}")
            elif k in hoisted:
                out.append(f"{k}=(na if not na({hoisted[k]}) else {self.expr(v, pre)})")
            else:
                out.append(f"{_safe_kw(k)}={self.expr(v, pre)}")
        return out

    def _const_int(self, e):
        """A const int expression: int literals and never-reassigned names bound to one, under + - * / and unary -."""
        if isinstance(e, Num):
            return e.v.isdigit()
        if isinstance(e, Name):
            return e.id in self.const_ints
        if isinstance(e, BinOp) and e.op in ("+", "-", "*", "/"):
            return self._const_int(e.l) and self._const_int(e.r)
        if isinstance(e, Unary) and e.op == "-":
            return self._const_int(e.e)
        return False

    def _builtin_over_method(self, name, pos, kw):
        """A plain call `name(...)` that no same-named user method can take is the builtin (a library's
        `method fill(string this, int size)` next to `fill(plot1=..., plot2=...)`); a function of that name
        is always the user's."""
        if name not in self.methods or name in self.funcs:
            return False
        return not any(len(pos) <= len(ps) and set(kw) <= set(ps) for ps in self.method_params[name])

    def call(self, e, pre):
        kw = dict((k, v) for k, v in e.kwargs if k != "transp"   # last one wins, as on TradingView
                  and not (k == "active" and _is_input(e)))   # UI-only; may name a sibling input
        pos = list(e.args)
        if _is_input(e) and "defval" in kw and pos:
            del kw["defval"]   # TV: the positional default wins (v4 robotrading ZZ-8, v5 UAlgo: 1206 trades = TV)
        args = [self.expr(a, pre) for a in pos]
        f = e.func
        callee = None
        builtin = isinstance(f, Name) and self._builtin_over_method(f.id, pos, kw)
        if isinstance(f, Name) and not builtin:
            callee = self.fdefs.get(f.id)
        elif isinstance(f, Attr) and f.attr in self.methods:
            callee = self.fdefs.get(f.attr)
        if callee is not None:   # keyword args follow the callee's (possibly renamed) params
            ren = getattr(callee, "param_renames", {})
            kwargs = [f"{_safe(ren.get(k, k))}={self.expr(v, pre)}" for k, v in kw.items()]
        elif isinstance(f, Attr) and isinstance(f.obj, Name) and f.obj.id == "strategy" and f.attr == "exit" \
                and self.version in (4, 5) and any(t in kw and a in kw for t, a in _EXIT_PAIRS):
            kwargs = self._exit_kwargs_v5(kw, pre)
        else:
            kwargs = [f"{_safe_kw(k)}={self.expr(v, pre)}" for k, v in kw.items()]
        if isinstance(f, Name) and f.id in self.fn_rename and not builtin:
            return f"{self.fn_rename[f.id]}({', '.join(args + kwargs)})"
        if isinstance(f, Name) and f.id in _SHADOW and f.id in LIB_NAMES:
            self.used.add(f.id)   # `bgcolor(bgcolor)`: the builtin, not the variable
            return f"{f.id}({', '.join(args + kwargs)})"
        # generic constructors
        if isinstance(f, Attr) and isinstance(f.obj, Name) and f.obj.id == "array" and f.attr in ("new", "from"):
            self.used.add("array")
            if f.attr == "from":
                return f"array.from_items({', '.join(args + kwargs)})"
            g = e.generic[0] if e.generic else None
            if g and g.name in ARRAY_NEW:
                return f"array.new_{g.name}({', '.join(args + kwargs)})"
            return f"array.new({', '.join(args + kwargs)})"
        if isinstance(f, Attr) and isinstance(f.obj, Name) and f.obj.id in ("map", "matrix") and f.attr == "new":
            self.used.add(f.obj.id)
            return f"{f.obj.id}.new({', '.join(args + kwargs)})"
        if isinstance(f, Attr) and isinstance(f.obj, Attr) and f.obj.attr == "all" and isinstance(f.obj.obj, Name) \
                and f.obj.obj.id in ("label", "line", "box", "table", "linefill", "polyline"):
            self.used |= {"array", f.obj.obj.id}   # label.all.size(): label.all is a module property (a function)
            return f"array.{f.attr}({', '.join([f'{f.obj.obj.id}.all'] + args + kwargs)})"
        # method call on a value: recv.m(...)
        is_ns =_is_ns_root(f, self) if isinstance(f, Attr) else True
        if isinstance(f, Attr) and isinstance(f.obj, Name) and f.obj.id in _SHADOW and f.obj.id in NS_MODULES:
            # `array.size(array)` namespace; `array.size()` method on the var; `array.new_float()` never a method
            is_ns = bool(e.args or e.kwargs) or f.attr.startswith("new") or f.attr == "from"
        if isinstance(f, Attr) and not is_ns:
            recv = self.expr(f.obj, pre)
            m = f.attr
            if m == "copy" and isinstance(f.obj, Name) and self.guessed.get(f.obj.id) == "ChartPoint":
                self.used.add("chart")   # PyneCore's ChartPoint has no .copy method (R0039)
                return f"chart.point.copy({recv})"
            target = self.fn_rename.get(m, _safe(m)) if m in self.methods else repr(m)
            if m in self.methods and _builtin_array_method(m):
                # PyneCore prefers the builtin on a list receiver: call the user method directly when the
                # arity is its own (Zigzag lib `unshift(arr, val, maxItems)` vs builtin `arr.unshift(val)`)
                ps = self.fdefs[m].params[1:]
                n = len(e.args) + len(e.kwargs)
                if sum(p.default is None for p in ps) <= n <= len(ps) and n != _builtin_arity(m):
                    return f"{target}({', '.join([recv] + args + kwargs)})"
            self.need.add("method_call")
            return f"method_call({', '.join([target, recv] + args + kwargs)})"
        if isinstance(f, (Name, Attr)) and _type_name(f) in PRIM and PRIM[_type_name(f)] in TYPE_IMPORTS \
                and len(e.args) == 1 and isinstance(e.args[0], Name) and e.args[0].id == "na":
            p = PRIM[_type_name(f)]   # line(na) -> na(Line)
            self.types_used.add(p); self.used.add("na")
            return f"na({p})"
        fn = self.expr(f, pre)
        if isinstance(f, Name) and f.id == "bool" and "bool" not in self.fdefs and len(args) == 1:
            self.need.add("_pine_bool"); self.used.add("na")   # Python's bool(na) is True; Pine's is false
            return f"_pine_bool({args[0]})"
        if isinstance(f, Name) and f.id in ("int", "float", "bool", "string", "color"):
            fn = {"string": "str", "color": "Color"}.get(f.id, f.id)
            if fn == "Color":
                self.types_used.add("Color")
        return f"{fn}({', '.join(args + kwargs)})"

    # ---------------------------------------------------------- types
    def ptype(self, tr):
        if tr is None:
            return None
        n = tr.name
        if n in PRIM:
            p = PRIM[n]
            if p in TYPE_IMPORTS:
                self.types_used.add(p)
            return p
        if n == "array":
            inner = self.ptype(tr.args[0]) if tr.args else None
            return f"list[{inner}]" if inner else "list"
        if n == "matrix":
            self.types_used.add("Matrix"); return "Matrix"
        if n == "map":
            return "dict"
        if n in self.udts or n in self.enums:
            return n
        return None

    def guess_type(self, v):
        if isinstance(v, Call) and isinstance(v.func, (Name, Attr)):
            tn = _type_name(v.func)
            if tn in PRIM and PRIM[tn] in TYPE_IMPORTS:
                self.types_used.add(PRIM[tn]); return PRIM[tn]
            if isinstance(v.func, Attr) and v.func.attr in ("new", "copy") and isinstance(v.func.obj, Name):
                o = v.func.obj.id
                if o in self.udts:
                    return o
                if o in PRIM and PRIM[o] in TYPE_IMPORTS:
                    self.types_used.add(PRIM[o]); return PRIM[o]
                if o == "array":
                    return "list"
                if o == "map":
                    return "dict"
                if o == "matrix":
                    self.types_used.add("Matrix"); return "Matrix"
            if isinstance(v.func, Attr) and isinstance(v.func.obj, Name) and v.func.obj.id == "array" \
                    and (v.func.attr.startswith("new") or v.func.attr in ("from", "copy", "slice", "concat")):
                return "list"
        # bool series history: Series[float] gives na before bar 0 (truthy in barssince), Series[bool] false as in Pine
        if isinstance(v, Call) and _type_name(v.func) in BOOL_CALLS:
            return "bool"
        if isinstance(v, ColorLit) or (isinstance(v, Attr) and isinstance(v.obj, Name) and v.obj.id == "color"):
            self.types_used.add("Color"); return "Color"
        if isinstance(v, Call) and _type_name(v.func) in ("color.new", "color.rgb", "color.from_gradient"):
            self.types_used.add("Color"); return "Color"
        if isinstance(v, Ternary):
            a = v.a if not (isinstance(v.a, Name) and v.a.id == "na") else v.b
            return self.guess_type(a)
        if isinstance(v, Name) and v.id in self.guessed:
            return self.guessed[v.id]
        if isinstance(v, Num):
            return "int" if v.v.isdigit() else "float"
        if isinstance(v, Str):
            return "str"
        if isinstance(v, Name) and v.id in ("true", "false"):
            return "bool"
        if isinstance(v, BinOp) and v.op in ("==", "!=", "<", ">", "<=", ">=", "and", "or"):
            return "bool"
        if isinstance(v, Unary) and v.op == "not":
            return "bool"
        return "float"

    def annotation(self, name, mode, tr, value):
        hist = name in self.series
        base = self.ptype(tr) or (self.guess_type(value) if hist or mode else None)
        self.guessed[name] = self.ptype(tr) or self.guess_type(value)
        if mode == "var":
            kind = "PersistentSeries" if hist else "Persistent"
        elif mode == "varip":
            kind = "IBPersistentSeries" if hist else "IBPersistent"
        elif hist:
            kind = "Series"
        else:
            return f": {base}" if (tr is not None and base) else ""
        self.need.add(kind)
        return f": {kind}[{base or 'float'}]"

    # ---------------------------------------------------------- statements
    def w(self, ind, s):
        self.out.append("    " * ind + s)

    def flush(self, ind, pre):
        for p in pre:
            self.w(ind, p)
        pre.clear()

    def block(self, stmts, ind, ret=False):
        if not stmts:
            self.w(ind, "pass"); return
        for k, s in enumerate(stmts):
            last = ret and k == len(stmts) - 1
            self.stmt(s, ind, last)

    def assign_struct(self, target, struct, ind, op="="):
        """x = if/switch ... : lower to statements assigning target in every branch."""
        s = struct.stmt
        if isinstance(s, (ForRange, ForIn, While)):
            # value of a loop = value of last body statement on the last iteration
            self.w(ind, f"{target} = na"); self.used.add("na")
            self.stmt(s, ind, assign_to=(target, op))
            return
        self.stmt(s, ind, assign_to=(target, op))

    def stmt(self, s, ind, is_last=False, assign_to=None):
        pre = []
        t = type(s)
        if is_last and assign_to is None and t in (ForRange, ForIn, While):
            # a function ending in a loop returns the loop's value (cRSI filterSignal: was na -> 0 trades)
            tmp = self.newtmp()
            self.w(ind, f"{tmp} = na"); self.used.add("na")
            self.stmt(s, ind, False, (tmp, "="))
            self.w(ind, f"return {tmp}")
            return
        if t is Decl:
            name = _safe(s.name)
            ann = self.annotation(s.name, s.mode, s.type, s.value)
            if s.type is not None:
                self.var_types[s.name] = s.type
            if isinstance(s.value, StructExpr):
                if ann:
                    self.w(ind, f"{name}{ann} = na"); self.used.add("na")
                self.assign_struct(name, s.value, ind)
            else:
                v = self.expr(s.value, pre)
                self.flush(ind, pre)
                self.w(ind, f"{name}{ann} = {v}")
            if is_last:
                self.w(ind, f"return {name}")
            return
        if t is TupleDecl:
            base = ", ".join(_safe(n) for n in s.names)
            names = base + "," if len(s.names) == 1 else base   # [x] = f(): unpack the 1-tuple
            if isinstance(s.value, StructExpr):
                tmp = self.newtmp()
                self.assign_struct(tmp, s.value, ind)
                if any(n in self.series for n in s.names):   # indexed later: each needs its own Series
                    for k, n in enumerate(s.names):
                        self.w(ind, f"{_safe(n)}{self.annotation(n, '', None, None)} = {tmp}[{k}]")
                else:
                    self.w(ind, f"{names} = {tmp}")
            else:
                v = self.expr(s.value, pre); self.flush(ind, pre)
                if any(n in self.series for n in s.names):
                    tmp = self.newtmp()
                    self.w(ind, f"{tmp} = {v}")
                    rtypes = self.fn_returns.get(s.value.func.id, []) if isinstance(s.value, Call) \
                        and isinstance(s.value.func, Name) else []
                    for k, n in enumerate(s.names):
                        hint = Name(f"__ret{k}") if k < len(rtypes) else None
                        if hint is not None:
                            self.guessed[hint.id] = rtypes[k]
                        ann = self.annotation(n, "", None, hint)
                        self.w(ind, f"{_safe(n)}{ann} = {tmp}[{k}]")
                else:
                    fn = self.fdefs.get(s.value.func.id) if isinstance(s.value, Call) \
                        and isinstance(s.value.func, Name) else None
                    arity = max((len(x.e.items) for x in _walk(fn.body) if isinstance(x, ExprStmt)
                                 and isinstance(x.e, TupleLit)), default=0) if fn else 0
                    # TV lets [a, b] = f() take the first two of a 3-tuple
                    self.w(ind, f"{base}, *_ = {v}" if arity > len(s.names) else f"{names} = {v}")
            if is_last:
                self.w(ind, f"return {names}")
            return
        if t is Assign:
            tgt = self.expr(s.target, pre)
            op = "=" if s.op == ":=" else s.op
            if isinstance(s.value, StructExpr):
                self.flush(ind, pre)
                self.assign_struct(tgt, s.value, ind, op)
            else:
                v = self.expr(s.value, pre); self.flush(ind, pre)
                self.w(ind, f"{tgt} {op} {v}")
            if is_last:
                self.w(ind, f"return {tgt}")
            return
        if t is ExprStmt and isinstance(s.e, Call) and any(k == "when" for k, _ in s.e.kwargs):
            # v4/v5 `when=` argument: the call only happens when the condition holds
            cond = next(v for k, v in s.e.kwargs if k == "when")
            call = Call(s.e.func, s.e.args, [(k, v) for k, v in s.e.kwargs if k != "when"], s.e.generic)
            self.stmt(If(cond, [ExprStmt(call, s.line)], [], s.line), ind)
            return
        if t is ExprStmt:
            v = self.expr(s.e, pre); self.flush(ind, pre)
            if assign_to:
                tgt, op = assign_to
                self.w(ind, f"{tgt} {op} {v}")
            elif is_last:
                self.w(ind, f"return {v}")
            else:
                self.w(ind, v)
            return
        if t is If:
            c = self.expr(s.cond, pre); self.flush(ind, pre)
            self.w(ind, f"if {c}:")
            self.branch(s.body, ind + 1, is_last, assign_to)
            orelse = s.orelse
            while len(orelse) == 1 and isinstance(orelse[0], If):
                o = orelse[0]
                pre2 = []
                c2 = self.expr(o.cond, pre2)
                if pre2:   # elif condition needs hoisting: fall back to nested else
                    break
                self.w(ind, f"elif {c2}:")
                self.branch(o.body, ind + 1, is_last, assign_to)
                orelse = o.orelse
            if orelse:
                self.w(ind, "else:")
                self.branch(orelse, ind + 1, is_last, assign_to)
            elif assign_to and assign_to[1] == "=":
                self.w(ind, "else:")
                self.w(ind + 1, f"{assign_to[0]} = na"); self.used.add("na")
            elif is_last:
                self.w(ind, "return na"); self.used.add("na")
            return
        if t is Switch:
            subj = None
            if s.subject is not None:
                subj = self.expr(s.subject, pre); self.flush(ind, pre)
                if not _simple(s.subject):
                    tmp = self.newtmp(); self.w(ind, f"{tmp} = {subj}"); subj = tmp
            first = True
            default = None
            base = ind
            for cond, body in s.cases:
                if cond is None:
                    default = body; continue
                c = self.expr(cond, pre)
                if pre and not first:   # the case needs statements first: open a nested else
                    self.w(ind, "else:")
                    ind += 1
                    first = True
                self.flush(ind, pre)
                test = f"{subj} == {c}" if subj is not None else c
                self.w(ind, f"{'if' if first else 'elif'} {test}:")
                first = False
                self.branch(body, ind + 1, is_last, assign_to)
            if default is not None:
                if first:
                    self.branch(default, ind, is_last, assign_to)
                else:
                    self.w(ind, "else:")
                    self.branch(default, ind + 1, is_last, assign_to)
            elif assign_to and assign_to[1] == "=" and not first:
                self.w(ind, "else:")
                self.w(ind + 1, f"{assign_to[0]} = na"); self.used.add("na")
            elif is_last:
                self.w(base, "return na"); self.used.add("na")
            return
        if t is ForRange:
            a = self.expr(s.start, pre); b = self.expr(s.end, pre)
            st = self.expr(s.step, pre) if s.step is not None else None
            self.flush(ind, pre)
            v = _safe(s.var)
            if _const_int(s.start) is not None and _const_int(s.end) is not None:
                ai, bi = _const_int(s.start), _const_int(s.end)
                stp = st or "1"
                rng = f"range({ai}, {bi + 1}, {stp})" if ai <= bi else f"range({ai}, {bi - 1}, -{stp})"
            else:
                stp = st or "1"
                # shortcut: Pine re-evaluates `to` every iteration; we evaluate it once
                self.need.add("_pine_range"); self.used.add("na")
                rng = f"_pine_range({a}, {b}, {stp})"
            self.w(ind, f"for {v} in {rng}:")
            self.loop_body(s.body, ind + 1, assign_to)
            if is_last:
                self.w(ind, "return na"); self.used.add("na")
            return
        if t is ForIn:
            it = self.expr(s.iter, pre); self.flush(ind, pre)
            if len(s.names) == 2:
                tr = self.var_types.get(s.iter.id) if isinstance(s.iter, Name) else None
                src = f"{it}.items()" if tr is not None and tr.name == "map" else f"enumerate({it})"
                self.w(ind, f"for {_safe(s.names[0])}, {_safe(s.names[1])} in {src}:")
            else:
                self.w(ind, f"for {_safe(s.names[0])} in {it}:")
            self.loop_body(s.body, ind + 1, assign_to)
            return
        if t is While:
            c = self.expr(s.cond, pre)
            if pre:
                # statements hoisted out of the condition (array reads and the like) are computed anew every time round:
                # Pine evaluates the condition on each iteration, and `continue` comes back to it too
                self.w(ind, "while True:")
                self.flush(ind + 1, pre)
                self.w(ind + 1, f"if not ({c}):")
                self.w(ind + 2, "break")
                self.loop_body(s.body, ind + 1, assign_to)
                return
            self.w(ind, f"while {c}:")
            self.loop_body(s.body, ind + 1, assign_to)
            return
        if t is Break:
            self.w(ind, "break"); return
        if t is Continue:
            self.w(ind, "continue"); return
        if t is FuncDef:
            self.funcdef(s, ind); return
        if t in (TypeDef, EnumDef, Import):
            return   # emitted at module level
        raise ConvertError(f"statement {t.__name__} not supported")

    def branch(self, body, ind, is_last, assign_to):
        if not body:
            self.w(ind, "pass"); return
        for k, st in enumerate(body):
            last = k == len(body) - 1
            if last and assign_to:
                self.stmt(st, ind, False, assign_to if isinstance(st, (ExprStmt, If, Switch)) else None)
                if not isinstance(st, (ExprStmt, If, Switch)):
                    _assign_last_value(self, st, ind, assign_to)
            else:
                self.stmt(st, ind, is_last and last)
        _pass_if_only_var(self, body, ind)

    def loop_body(self, body, ind, assign_to):
        if not body:
            self.w(ind, "pass"); return
        for k, st in enumerate(body):
            last = k == len(body) - 1
            if last and assign_to and isinstance(st, ExprStmt):
                self.stmt(st, ind, False, assign_to)
            else:
                self.stmt(st, ind)
                if last and assign_to:
                    _assign_last_value(self, st, ind, assign_to)
        _pass_if_only_var(self, body, ind)

    def funcdef(self, f, ind):
        params = []
        seen_default = False
        for k, p in enumerate(f.params):
            ann = ""
            if f.method and k == 0:
                pt = self.ptype(p.type)
                ann = f": {pt}" if pt else ""
            elif p.name in self._fn_series:
                self.need.add("Series"); ann = f": Series[{self.ptype(p.type) or 'float'}]"
            elif p.type is not None and self.ptype(p.type):
                ann = f": {self.ptype(p.type)}"
            d = ""
            if p.default is not None:
                pre = []
                d = " = " + self.expr(p.default, pre)
                seen_default = True
            elif seen_default:   # Pine allows a required param after an optional one; Python does not
                d = " = na"; self.used.add("na")
            params.append(f"{_safe(p.name)}{ann}{d}")
        if f.method:
            self.need.add("method")
            self.w(ind, "@method")
        if f.name in self.overloaded:
            self.need.add("overload")
            self.w(ind, "@overload")
        ret = f" -> {self.ptype(f.params[0].type)}" if id(f) in self.returns_this else ""
        self.w(ind, f"def {self.fn_rename.get(f.name, _safe(f.name))}({', '.join(params)}){ret}:")
        self.block(f.body, ind + 1, ret=True)
        last = f.body[-1] if f.body else None
        if isinstance(last, ExprStmt) and isinstance(last.e, TupleLit):   # remember tuple item types
            self.fn_returns[f.name] = [self.guess_type(x) for x in last.e.items]
        self.w(0, "") if ind == 0 else None

    # ---------------------------------------------------------- module
    def run(self, title_hint=""):
        tree = self.tree
        decl = None
        body = []
        for s in tree:
            if isinstance(s, ExprStmt) and isinstance(s.e, Call) and isinstance(s.e.func, Name) \
                    and s.e.func.id in ("indicator", "strategy", "library", "study") and decl is None:
                decl = s.e
            else:
                body.append(s)
        if decl is None:
            raise ConvertError("no indicator()/strategy() declaration")
        kind = {"study": "indicator"}.get(decl.func.id, decl.func.id)
        if self.imports:
            raise ConvertError(f"imports Pine libraries: {sorted(self.imports)}")
        renamed = set(self.fn_rename)
        params = {p.name for n in _walk(tree) if isinstance(n, FuncDef) for p in n.params}
        _SHADOW.clear()
        _SHADOW.update((_assigned_names(tree) | params) & NAMESPACES)
        self.declared_all = _assigned_names(tree) | ((self.funcs | self.methods) - renamed) | self.udts | self.enums
        self._fn_series = self.series   # params indexed anywhere get Series

        # constants (never reassigned, literal-built) live at module level: input defaults use them
        reassigned = {_root_name(n.target) for n in _walk(tree) if isinstance(n, Assign)}
        consts, const_names = [], set()
        for s in body:
            if isinstance(s, Decl) and s.mode != "varip" and s.name not in reassigned and s.name not in self.series \
                    and not isinstance(s.value, StructExpr) and _is_const(s.value, const_names, self):
                consts.append(s); const_names.add(s.name)
        body = [s for s in body if s not in consts]

        # module-level: enums, types, then functions/methods that do not capture main() names
        # inputs (also those nested in expressions and functions) become main() parameters
        inputs = [s for s in body if isinstance(s, Decl) and not s.mode and isinstance(s.value, Call)
                  and _is_input(s.value)]
        body = [s for s in body if s not in inputs]
        for s in body:
            _hoist_inputs(s, inputs)
        main_names = _assigned_names([s for s in body if not isinstance(s, FuncDef)]) | {i.name for i in inputs}
        fdefs = [s for s in body if isinstance(s, FuncDef)]
        inner_names = {f.name for f in fdefs if _free_names(f) & main_names}
        grew = True
        while grew:   # a function calling a main()-nested function must be nested too
            grew = False
            for f in fdefs:
                if f.name not in inner_names and _free_names(f) & inner_names:
                    inner_names.add(f.name); grew = True
        inner = [f for f in fdefs if f.name in inner_names]
        top_funcs = [f for f in fdefs if f.name not in inner_names]

        mod = []
        self.out = mod
        for s in tree:
            if isinstance(s, EnumDef):
                self.need.add("Enum")
                self.w(0, f"class {s.name}(Enum):")
                for m, title in s.members:
                    self.w(1, f"{_safe(m)} = {repr(title if title is not None else m)}")
                self.w(0, "")
        for s in tree:
            if isinstance(s, TypeDef):
                self.need.add("udt")
                self.w(0, "@udt")
                self.w(0, f"class {s.name}:")
                if not s.fields:
                    self.w(1, "pass")
                for fname, ftype, fdef in s.fields:
                    pt = self.ptype(ftype) or "float"
                    pre = []
                    if fdef is None:
                        d = " = na"
                    elif _literal(fdef):
                        d = f" = {self.expr(fdef, pre)}"
                    else:   # per-bar default (hl2, bar_index...): evaluated at .new(), as in Pine
                        self.need.add("field")
                        d = f" = field(default_factory=lambda: {self.expr(fdef, pre)})"
                    self.used.add("na")
                    self.w(1, f"{_safe_attr(fname)}: {pt}{d}")   # as accessed: `x.object`, not object_
                self.w(0, "")
        for s in consts:
            pre = []
            self.w(0, f"{_safe(s.name)} = {self.expr(s.value, pre)}")
        if consts:
            self.w(0, "")
        for s in top_funcs:
            self.funcdef(s, 0)

        # main()
        rest = [s for s in body if not (isinstance(s, FuncDef) and s not in inner)]
        main_lines = []
        self.out = main_lines
        for s in rest:
            self.stmt(s, 1)

        dec_pre = []
        dkw = dict(decl.kwargs)
        dec_args = [self.expr(a, dec_pre) for a in decl.args] + \
                   [f"{_safe_kw(k)}={self.expr(v, dec_pre)}" for k, v in dkw.items()]
        # PyneCore's declaration defaults differ from TradingView's: state TradingView's explicitly
        given = {k for k, _ in decl.kwargs} | set(_POSITIONAL[kind][:len(decl.args)])
        for k, v in _tv_defaults(kind, self.version).items():
            if k not in given:
                dec_args.append(f"{k}={v}")
                if v.startswith("strategy."):
                    self.used.add("strategy")
        params = []
        for s in inputs:
            pre = []
            v = self.expr(s.value, pre)
            pt = self.ptype(s.type) or _input_type(s.value)
            dv = _enum_defval(s.value)
            if dv is not None and not s.type:   # the enum class itself: `float` hid it from overload pinning
                pt = self.expr(dv.obj, [])
            if pt in TYPE_IMPORTS:
                self.types_used.add(pt)
            if s.name in self.series or pt == "Series[float]":
                self.need.add("Series"); pt = "Series[float]"
            params.append(f"        {_safe(s.name)}: {pt} = {v},")
        self.used.add("script")

        head = ['"""', "@pyne", f"Converted from Pine Script by pine2pyne. {title_hint}".rstrip(), '"""']
        lib = sorted(self.used & (LIB_NAMES | {"string"}))
        types = sorted((self.types_used | (self.need & {"Series", "Persistent", "IBPersistent",
                                                         "PersistentSeries", "IBPersistentSeries"})))
        if types:
            head.append(f"from pynecore.types import {', '.join(types)}")
        if "udt" in self.need:
            head.append("from pynecore.core.pine_udt import udt")
        if "field" in self.need:
            head.append("from dataclasses import field")
        if self.need & {"method", "method_call"}:
            head.append(f"from pynecore.core.pine_method import {', '.join(sorted(self.need & {'method', 'method_call'}))}")
        if "overload" in self.need:
            head.append("from pynecore.core.overload import overload")
        if "Enum" in self.need:
            head.append("from enum import StrEnum as Enum")
        head.append(f"from pynecore.lib import {', '.join(lib)}")
        head.append("")
        if "_pine_range" in self.need:
            head += ["", "def _pine_range(a, b, step):",
                     "    # Pine `for i = a to b by step`: inclusive, counts down when a > b, no loop when a bound is na",
                     "    if na(a) or na(b):",
                     "        return ()",
                     "    a, b, step = int(a), int(b), abs(int(step)) or 1",
                     "    return range(a, b + 1, step) if a <= b else range(a, b - 1, -step)", ""]
        if "_pine_bool" in self.need:
            head += ["", "def _pine_bool(x):", "    return False if na(x) else bool(x)", ""]
        if any("_iff(" in l for l in mod + main_lines):
            head += ["", "def _iff(cond, a, b):", "    return a if cond else b", ""]
        out = head + mod
        out.append(f"@script.{kind}({', '.join(dec_args)})")
        if params:
            out.append("def main(")
            out.extend(params)
            out.append("):")
        else:
            out.append("def main():")
        out.extend(main_lines or ["    pass"])
        return "\n".join(out) + "\n"


def _builtin_array_method(m):
    from pynecore.lib import array
    return callable(getattr(array, m, None))


def _builtin_arity(m):
    """Arguments after the receiver that PyneCore's array.<m> takes (positional, without defaults)."""
    import inspect
    from pynecore.lib import array
    try:
        ps = list(inspect.signature(getattr(array, m)).parameters.values())[1:]
    except (TypeError, ValueError):
        return -1
    return sum(p.default is p.empty and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) for p in ps)


def _pass_if_only_var(em, body, ind):
    if all(isinstance(s, Decl) and s.mode for s in body):
        em.w(ind, "pass")   # PyneCore hoists var declarations out of the block, leaving it empty


def _assign_last_value(em, st, ind, assign_to):
    """Last statement of a value-branch that is a declaration/assignment: its value is the result."""
    tgt, op = assign_to
    if isinstance(st, Decl):
        em.w(ind, f"{tgt} {op} {_safe(st.name)}")
    elif isinstance(st, Assign):
        em.w(ind, f"{tgt} {op} {em.expr(st.target, [])}")


def _is_ns_root(attr, em):
    root = attr
    while isinstance(root, Attr):
        root = root.obj
    if not isinstance(root, Name):
        return False
    n = root.id
    if n in em.udts or n in em.enums or n in em.imports:
        return True
    if n in _SHADOW and n in NS_MODULES:
        return True
    return n in NAMESPACES and n not in em.declared_all


_POSITIONAL = {
    "strategy": ["title", "shorttitle", "overlay", "format", "precision", "scale", "pyramiding",
                 "calc_on_order_fills", "calc_on_every_tick", "max_bars_back", "backtest_fill_limits_assumption",
                 "default_qty_type", "default_qty_value", "initial_capital", "currency", "slippage",
                 "commission_type", "commission_value", "process_orders_on_close", "close_entries_rule",
                 "margin_long", "margin_short"],
    "indicator": ["title", "shorttitle", "overlay"],
    "library": ["title", "overlay"],
}


def _tv_defaults(kind, version):
    """TradingView's declaration defaults where PyneCore's differ (per Pine version)."""
    d = {}
    if version < 6:
        d["na_bool"] = "True"          # v4/v5 bool can be na
    if kind == "strategy":
        d.update(use_bar_magnifier="False")
        # measured against TradingView: v4/v5 = 1 contract on 1,000,000 without margin; v6 = PyneCore's own
        # defaults (100% of equity on 100,000, margin 100) -- fixed-1 on v6 left 9/11 such scripts unmatched
        if version < 6:
            d.update(default_qty_type="strategy.fixed", default_qty_value="1")
            d.update(margin_long="0", margin_short="0", close_by_id="True", initial_capital="1000000")
            if version <= 4:   # measured: v4 percent-of-equity scripts came out exactly 10x TradingView's
                d["initial_capital"] = "100000"
    return d


def _hoist_calls(e, em, pre, only=None):
    """Copy of e where every call (outside a ternary branch; only those `only` accepts) is replaced by a temp
    evaluated in pre."""
    if isinstance(e, Call) and (only is None or only(e)):
        tmp = em.newtmp()
        pre.append(f"{tmp} = {em.expr(e, pre)}")
        return Name(tmp)
    if isinstance(e, BinOp):
        return BinOp(e.op, _hoist_calls(e.l, em, pre, only), _hoist_calls(e.r, em, pre, only))
    if isinstance(e, Unary):
        return Unary(e.op, _hoist_calls(e.e, em, pre, only))
    if isinstance(e, Ternary) and only is None and any(isinstance(x, Call) for x in _walk(e)):
        # `c and (k ? f() : g())` (VWAP and BB): the ternary runs every bar, its branch choice stays its own
        tmp = em.newtmp()
        pre.append(f"{tmp} = {em.expr(e, pre)}")
        return Name(tmp)
    return e


def _history_only(fn, fdefs, seen=()):
    """None if user function fn keeps state or has effects; else whether it reads builtin history (close[i])."""
    hist = False
    for n in _walk(fn.body):
        if isinstance(n, Decl) and n.mode:
            return None
        if isinstance(n, Index):
            if not (isinstance(n.obj, Name) and n.obj.id in PRICE_SOURCES | {"time"}):
                return None
            hist = True
        if isinstance(n, Call):
            tn = _type_name(n.func) or ""
            if tn in fdefs:
                sub = None if tn in seen else _history_only(fdefs[tn], fdefs, seen + (fn.name,))
                if sub is None:
                    return None
                hist |= sub
            elif not (tn in ("nz", "na") or (tn.startswith("math.") and tn != "math.random")):
                return None
    return hist


def _literal(e):
    if isinstance(e, (Num, Str, ColorLit)):
        return True
    if isinstance(e, Name):
        return e.id in ("true", "false", "na")
    if isinstance(e, Unary):
        return _literal(e.e)
    return False


def _root_name(e):
    while isinstance(e, (Attr, Index)):
        e = e.obj
    return e.id if isinstance(e, Name) else None


def _is_const(e, known, em):
    if isinstance(e, (Num, Str, ColorLit)):
        return True
    if isinstance(e, Name):
        return e.id in ("true", "false", "na") or e.id in known
    if isinstance(e, Attr) and _type_name(e) in STRATEGY_CONSTS:
        return True
    if isinstance(e, Attr):
        r = _root_name(e)
        # per-bar values (ta.vwap, barstate.isfirst, strategy.position_size) are not constants
        return r is not None and r in NAMESPACES and r not in em.declared_all and r not in em.udts \
            and r not in ("ta", "request", "strategy", "barstate", "chart", "dayofweek") and e.attr != "all"
    if isinstance(e, Unary):
        return _is_const(e.e, known, em)
    if isinstance(e, BinOp):
        return _is_const(e.l, known, em) and _is_const(e.r, known, em)
    if isinstance(e, Ternary):
        return all(_is_const(x, known, em) for x in (e.c, e.a, e.b))
    tn = _type_name(e.func) if isinstance(e, Call) else None
    if tn and (tn in ("timestamp", "int", "float") or tn.split(".")[0] in ("color", "math", "str")):
        return all(_is_const(a, known, em) for a in e.args) and all(_is_const(v, known, em) for _, v in e.kwargs)
    return False


STRATEGY_CONSTS = {f"strategy.{a}" for a in ("fixed", "cash", "percent_of_equity", "long", "short")}


def _hoist_inputs(node, inputs):
    """Replace input.*() calls nested in expressions with a main() parameter name."""
    if not hasattr(node, "__dataclass_fields__"):
        return
    for fname in node.__dataclass_fields__:
        v = getattr(node, fname)
        if isinstance(v, Call) and _is_input(v):
            name = f"__input_{len(inputs) + 1}__"
            inputs.append(Decl(name, v))
            setattr(node, fname, Name(name))
        elif isinstance(v, list):
            for k, x in enumerate(v):
                if isinstance(x, Call) and _is_input(x):
                    name = f"__input_{len(inputs) + 1}__"
                    inputs.append(Decl(name, x)); v[k] = Name(name)
                elif isinstance(x, tuple):
                    lst = list(x)
                    for j, y in enumerate(lst):
                        if isinstance(y, Call) and _is_input(y):
                            name = f"__input_{len(inputs) + 1}__"
                            inputs.append(Decl(name, y)); lst[j] = Name(name)
                        else:
                            _hoist_inputs(y, inputs)
                    v[k] = tuple(lst)
                else:
                    _hoist_inputs(x, inputs)
        else:
            _hoist_inputs(v, inputs)


def _type_name(f):
    if isinstance(f, Name):
        return f.id
    if isinstance(f, Attr) and isinstance(f.obj, Name):
        return f"{f.obj.id}.{f.attr}"
    return None


def _safe_attr(a):
    return a + "_" if keyword.iskeyword(a) else a


def _safe_kw(k):
    return k + "_" if keyword.iskeyword(k) else k


def _simple(e):
    return isinstance(e, (Name, Num, Str))


def _const_int(e):
    if isinstance(e, Num) and e.v.isdigit():
        return int(e.v)
    if isinstance(e, Unary) and e.op == "-" and isinstance(e.e, Num) and e.e.v.isdigit():
        return -int(e.e.v)
    return None


def _is_input(c):
    f = c.func
    return (isinstance(f, Name) and f.id == "input") or \
           (isinstance(f, Attr) and isinstance(f.obj, Name) and f.obj.id == "input")


BOOL_CALLS = {"ta.crossover", "ta.crossunder", "ta.cross", "ta.rising", "ta.falling", "na",
              "crossover", "crossunder", "cross", "rising", "falling"}
_EXIT_PAIRS = (("profit", "limit"), ("loss", "stop"), ("trail_points", "trail_price"))
PRICE_SOURCES = {"open", "high", "low", "close", "volume", "hl2", "hlc3", "ohlc4", "hlcc4"}


def _input_type(c):
    f = c.func
    k = f.attr if isinstance(f, Attr) else ""
    if not k:   # generic input(defval, ...): type follows defval
        dv = c.args[0] if c.args else next((v for n, v in c.kwargs if n == "defval"), None)
        if isinstance(dv, Name) and dv.id in PRICE_SOURCES:
            return "Series[float]"
        if isinstance(dv, Name) and dv.id in ("true", "false"):
            return "bool"
        if isinstance(dv, Num):
            return "int" if dv.v.isdigit() else "float"
        if isinstance(dv, Str):
            return "str"
        return "float"
    return {"int": "int", "float": "float", "bool": "bool", "string": "str", "color": "Color",
            "source": "Series[float]", "timeframe": "str", "session": "str", "symbol": "str",
            "price": "float", "time": "int", "text_area": "str"}.get(k, "float")


def _methods_returning_this(tree, udts):
    """ids of the methods on a user type whose value is `this` — directly, or through a same-type method
    call that is itself one (a greatest fixpoint, so `init` calling `init` on `this` counts). PyneCore cannot
    type such a cycle; the annotation it gets instead keeps the module's overload pins (Template Trailing)."""
    defs = [d for d in _walk(tree) if isinstance(d, FuncDef) and d.method and d.params
            and isinstance(d.params[0].type, TypeRef) and d.params[0].type.name in udts]
    key = lambda d: (d.name, d.params[0].type.name)

    def value(d):
        last = d.body[-1] if d.body else None
        return last.e if isinstance(last, ExprStmt) else None

    def ok(d, e, cand):
        if isinstance(e, Name):
            return e.id == "this"
        if isinstance(e, Call) and isinstance(e.func, Attr) and isinstance(e.func.obj, Name) \
                and e.func.obj.id == "this":
            return (e.func.attr, key(d)[1]) in cand
        if isinstance(e, Call) and isinstance(e.func, Name) and e.args \
                and isinstance(e.args[0], Name) and e.args[0].id == "this":
            return (e.func.id, key(d)[1]) in cand
        return False

    cand = {key(d) for d in defs}
    changed = True
    while changed:
        changed = False
        for d in defs:
            if key(d) in cand and not ok(d, value(d), cand):
                cand.discard(key(d)); changed = True
    return {id(d) for d in defs if key(d) in cand}


def _enum_defval(c):
    """The `Enum.member` default of an input.enum() call, or None."""
    f = c.func
    if not (isinstance(f, Attr) and f.attr == "enum"):
        return None
    dv = c.args[0] if c.args else next((v for n, v in c.kwargs if n == "defval"), None)
    return dv if isinstance(dv, Attr) else None


def _free_names(fn):
    params = {p.name for p in fn.params}
    local = _assigned_names(fn.body) | params
    used = {n.id for n in _walk(fn.body) if isinstance(n, Name)}
    used |= {n.id for p in fn.params if p.default is not None for n in _walk(p.default) if isinstance(n, Name)}
    return used - local


def convert(src: str, title_hint: str = "") -> str:
    if "&quot;" in src or "&lt;" in src or "&gt;" in src:   # HTML-escaped page scrape
        import html
        src = html.unescape(src)
    if "##input(" in src or "##id=" in src:
        raise ConvertError("not Pine source (compiled/protected script)")
    import re
    m = re.search(r"//\s*@version\s*=\s*(\d+)", src)
    version = int(m.group(1)) if m else 1
    tree = parse(src)
    from . import libs
    try:
        libs.inline(tree)
    except libs.LibraryNotFound as e:
        raise ConvertError(str(e))
    if version <= 4:
        from . import v4
        v4.upgrade(tree)
    from . import scopes
    scopes.apply(tree, set())
    em = Emitter(tree)
    em.version = version
    return em.run(title_hint)
