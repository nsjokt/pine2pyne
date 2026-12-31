"""Pine block scoping on Python's function scoping.

In Pine a declaration (`x = ...`) inside a block or function creates a NEW variable that hides an
outer one of the same name. Python would overwrite the outer one (or make the name local to the
whole function). This pass renames such inner declarations and their later uses.
"""
from .parser import (Decl, TupleDecl, Assign, ExprStmt, If, ForRange, ForIn, While, Switch, FuncDef,
                     StructExpr, Name, Attr, Index, Call, BinOp, Unary, Ternary, TupleLit)

_counter = [0]
_TOP = set()   # names declared in the main body, even later: a block-local one must not alias them


def _fresh(n):
    _counter[0] += 1
    return f"{n}__s{_counter[0]}"


def _rename_expr(e, env):
    if e is None or not env:
        return
    if isinstance(e, Name):
        if e.id in env:
            e.id = env[e.id]
    elif isinstance(e, Attr):
        _rename_expr(e.obj, env)
    elif isinstance(e, Index):
        _rename_expr(e.obj, env); _rename_expr(e.idx, env)
    elif isinstance(e, Call):
        if not isinstance(e.func, Name):          # a called Name is a function, never a variable
            _rename_expr(e.func, env)
        for a in e.args:
            _rename_expr(a, env)
        for _, v in e.kwargs:
            _rename_expr(v, env)
    elif isinstance(e, BinOp):
        _rename_expr(e.l, env); _rename_expr(e.r, env)
    elif isinstance(e, Unary):
        _rename_expr(e.e, env)
    elif isinstance(e, Ternary):
        _rename_expr(e.c, env); _rename_expr(e.a, env); _rename_expr(e.b, env)
    elif isinstance(e, TupleLit):
        for x in e.items:
            _rename_expr(x, env)


def _struct(st, visible, env):
    """Rename inside a compound statement (its header expressions use env, its bodies are new scopes)."""
    if isinstance(st, If):
        _rename_expr(st.cond, env)
        scope(st.body, visible, env)
        scope(st.orelse, visible, env)
    elif isinstance(st, ForRange):
        _rename_expr(st.start, env); _rename_expr(st.end, env); _rename_expr(st.step, env)
        v, e2 = set(visible), dict(env)
        if st.var in v:
            new = _fresh(st.var); e2[st.var] = new; st.var = new
        v.add(st.var)
        scope(st.body, v, e2)
    elif isinstance(st, ForIn):
        _rename_expr(st.iter, env)
        v, e2 = set(visible), dict(env)
        for k, n in enumerate(st.names):
            if n in v:
                new = _fresh(n); e2[n] = new; st.names[k] = new
            v.add(st.names[k])
        scope(st.body, v, e2)
    elif isinstance(st, While):
        _rename_expr(st.cond, env)
        scope(st.body, visible, env)
    elif isinstance(st, Switch):
        _rename_expr(st.subject, env)
        for cond, body in st.cases:
            _rename_expr(cond, env)
            scope(body, visible, env)


def scope(stmts, visible, env, top=False):
    visible, env = set(visible), dict(env)
    if not top:
        visible |= _TOP
    for st in stmts:
        if isinstance(st, Decl):
            if isinstance(st.value, StructExpr):
                _struct(st.value.stmt, visible, env)
            else:
                _rename_expr(st.value, env)
            if st.name in visible:
                new = _fresh(st.name); env[st.name] = new; st.name = new
            visible.add(st.name)
        elif isinstance(st, TupleDecl):
            if isinstance(st.value, StructExpr):
                _struct(st.value.stmt, visible, env)
            else:
                _rename_expr(st.value, env)
            for k, n in enumerate(st.names):
                if n in visible:
                    new = _fresh(n); env[n] = new; st.names[k] = new
                visible.add(st.names[k])
        elif isinstance(st, Assign):
            _rename_expr(st.target, env)
            if isinstance(st.value, StructExpr):
                _struct(st.value.stmt, visible, env)
            else:
                _rename_expr(st.value, env)
        elif isinstance(st, ExprStmt):
            _rename_expr(st.e, env)
        elif isinstance(st, FuncDef):
            fenv = dict(env)
            st.param_renames = {}
            for p in st.params:
                _rename_expr(p.default, env)
                if p.name in visible:   # a param hiding an outer variable gets its own name
                    new = _fresh(p.name); fenv[p.name] = new; st.param_renames[p.name] = new; p.name = new
                else:
                    fenv.pop(p.name, None)
            scope(st.body, visible | {p.name for p in st.params}, fenv)
        else:
            _struct(st, visible, env)


def apply(tree, global_names):
    """global_names: names visible everywhere (module constants, inputs). Main body is the top scope."""
    _counter[0] = 0
    _TOP.clear()
    _TOP.update(n for st in tree for n in ([st.name] if isinstance(st, Decl) else
                                         st.names if isinstance(st, TupleDecl) else []))
    scope(tree, set(global_names), {}, top=True)
