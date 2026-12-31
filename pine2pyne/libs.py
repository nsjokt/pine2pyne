"""Inline imported Pine libraries (`import user/lib/N as alias`) into the importing script's AST.

The library's functions, types, enums and constants become top-level definitions named `<alias>__<name>`;
`alias.name` in the script is rewritten to that name. Members the library does not define keep their
builtin meaning (an alias spelling `ta` still answers `ta.atr` from the builtin, as on TradingView).
Library demo code (plots, tables at top level) is dropped: only what the definitions use is kept.
"""
import os
import pathlib
import re

from .parser import (parse, Name, Attr, Call, TypeRef, FuncDef, TypeDef, EnumDef, Decl, TupleDecl, ExprStmt,
                     Import, Param)

LIB_DIRS = [pathlib.Path(p) for p in os.environ.get("PINE2PYNE_LIBS", "").split(os.pathsep) if p] + \
           [pathlib.Path("libs")]


class LibraryNotFound(Exception):
    pass


def _load(path):
    m = re.fullmatch(r"([\w.-]+)/(\w+)/(\d+)", path)
    if not m:
        raise LibraryNotFound(f"bad import path {path!r}")
    for d in LIB_DIRS:
        f = d / m[1] / m[2] / f"{m[3]}.pine"
        if f.exists():
            return f.read_text()
    raise LibraryNotFound(f"library source not found: {path} (save it as libs/{path}.pine, or in a folder named by PINE2PYNE_LIBS)")


def _children(n):
    for f in n.__dataclass_fields__:
        yield f, getattr(n, f)


def _rename(node, ren, local=frozenset()):
    """Rename Name ids / TypeRef names in ren (except names local to the enclosing function)."""
    if isinstance(node, list):
        for k, x in enumerate(node):
            if isinstance(x, tuple):
                node[k] = tuple(_rename_tuple(x, ren, local))
            else:
                _rename(x, ren, local)
        return
    if not hasattr(node, "__dataclass_fields__"):
        return
    if isinstance(node, Name) and node.id in ren and node.id not in local:
        node.id = ren[node.id]
        return
    if isinstance(node, TypeRef):
        if node.name in ren:
            node.name = ren[node.name]
        _rename(node.args, ren, local)
        return
    if isinstance(node, FuncDef):
        from .emitter import _assigned_names
        inner = set(local) | {p.name for p in node.params} | _assigned_names(node.body)
        for p in node.params:
            _rename(p.type, ren, local)
            _rename(p.default, ren, local)
        _rename(node.body, ren, frozenset(inner))
        return
    for _, v in _children(node):
        if isinstance(v, tuple):
            _rename_tuple(v, ren, local)
        else:
            _rename(v, ren, local)


def _rename_tuple(t, ren, local):
    for x in t:
        _rename(x, ren, local)
    return t


def _used_names(node):
    from .emitter import _walk
    out = set()
    for n in _walk(node):
        if isinstance(n, Name):
            out.add(n.id)
        elif isinstance(n, TypeRef):
            out.add(n.name)
    return out


def _library_defs(path, alias, version_of, depth):
    src = _load(path)
    tree = parse(src)
    inline(tree, depth + 1)
    tree = [s for s in tree if not (isinstance(s, ExprStmt) and isinstance(s.e, Call)
                                    and isinstance(s.e.func, Name) and s.e.func.id == "library")]
    defs = [s for s in tree if isinstance(s, (FuncDef, TypeDef, EnumDef))]
    decls = {}
    for s in tree:
        if isinstance(s, Decl):
            decls[s.name] = s
        elif isinstance(s, TupleDecl):
            for n in s.names:
                decls[n] = s
    # keep the top-level declarations the definitions use (transitively); drop demo code
    keep, todo = [], _used_names(defs)
    seen = set()
    while todo:
        n = todo.pop()
        if n in decls and n not in seen:
            seen.add(n)
            st = decls[n]
            if st not in keep:
                keep.append(st)
                todo |= _used_names(st.value)
    keep.sort(key=tree.index)
    names = {s.name for s in defs if not (isinstance(s, FuncDef) and s.method)} | set(seen)
    prefix = re.sub(r"\W", "_", path) + "__"   # per library version: nested imports may reuse an alias
    ren = {n: prefix + n for n in names}
    # methods keep their name; `alias.method(x, ...)` (a method called as a function) -> `method(x, ...)`
    ren.update({s.name: s.name for s in defs if isinstance(s, FuncDef) and s.method and s.name not in ren})
    body = keep + defs
    for s in body:
        if isinstance(s, (FuncDef, TypeDef, EnumDef)) and s.name in ren:
            s.name = ren[s.name]
        elif isinstance(s, Decl) and s.name in ren:
            s.name = ren[s.name]
        elif isinstance(s, TupleDecl):
            s.names = [ren.get(n, n) for n in s.names]
    for s in body:
        if isinstance(s, TypeDef):
            s.fields = [(fn, _rn_type(ft, ren), fd) for fn, ft, fd in s.fields]
            for _, _, fd in s.fields:
                _rename(fd, ren)
        else:
            _rename(s, ren)
    m = re.search(r"//\s*@version\s*=\s*(\d+)", src)
    version_of[prefix] = int(m.group(1)) if m else 6
    return body, ren


def _rn_type(t, ren):
    if t is not None:
        _rename(t, ren)
    return t


def _rewrite_alias(node, alias, ren):
    """alias.member -> Name(prefixed member); 'alias.T' type refs -> prefixed type."""
    if isinstance(node, list):
        for k, x in enumerate(node):
            if isinstance(x, tuple):
                node[k] = tuple(_rewrite_alias(y, alias, ren) for y in x)
            else:
                node[k] = _rewrite_alias(x, alias, ren)
        return node
    if isinstance(node, tuple):
        return tuple(_rewrite_alias(y, alias, ren) for y in node)
    if not hasattr(node, "__dataclass_fields__"):
        return node
    if isinstance(node, Attr) and isinstance(node.obj, Name) and node.obj.id == alias and node.attr in ren:
        return Name(ren[node.attr])
    if isinstance(node, TypeRef) and node.name.startswith(alias + ".") and node.name[len(alias) + 1:] in ren:
        node.name = ren[node.name[len(alias) + 1:]]
    if isinstance(node, TypeDef):
        node.fields = [(fn, _rewrite_alias(ft, alias, ren), _rewrite_alias(fd, alias, ren))
                       for fn, ft, fd in node.fields]
        return node
    for f, v in _children(node):
        setattr(node, f, _rewrite_alias(v, alias, ren))
    return node


def _mentions(node, alias):
    """True when alias appears anywhere in node as a name or a dotted type/name prefix."""
    if isinstance(node, str):
        return node == alias or node.startswith(alias + ".")
    if isinstance(node, (list, tuple)):
        return any(_mentions(x, alias) for x in node)
    if hasattr(node, "__dataclass_fields__"):
        return any(_mentions(getattr(node, f), alias) for f in node.__dataclass_fields__)
    return False


def _uses_its_methods(rest, path):
    """Whether the script calls one of the library's methods (`x.m(...)`): such a use never names the alias
    (Template Trailing: `import jason5480/math_utils/11`, used only as `qty.ceil(digits)`)."""
    try:
        src = _load(path)
    except LibraryNotFound:
        return False
    methods = set(re.findall(r"^export\s+method\s+(\w+)", src, re.M))
    from .emitter import _walk
    return any(isinstance(n, Call) and isinstance(n.func, Attr) and n.func.attr in methods for n in _walk(rest))


def inline(tree, depth=0):
    """Replace every Import in tree (a statement list) by the library's definitions, in place."""
    if depth > 8:
        raise LibraryNotFound("library import chain too deep")
    imports = [s for s in tree if isinstance(s, Import)]
    if not imports:
        return tree
    version_of = {}
    head = []
    for imp in imports:
        rest = [x for x in tree if not isinstance(x, Import)]
        if not _mentions(rest, imp.alias) and not _uses_its_methods(rest, imp.path):
            continue   # imported but never used (Enhanced OB Retest: TradingView/Strategy/3): no source needed
        body, ren = _library_defs(imp.path, imp.alias, version_of, depth)
        head += body
        rest = [s for s in tree if not isinstance(s, Import)]
        _rewrite_alias(rest, imp.alias, ren)
    rest = [s for s in tree if not isinstance(s, Import)]
    # keep the script's declaration statement first
    first = [s for s in rest[:1] if isinstance(s, ExprStmt)]
    tree[:] = first + head + rest[len(first):]
    return tree
