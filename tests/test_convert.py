"""Regression checks for pine2pyne. Each case is a construct that once broke on real scripts."""
import ast
import pathlib

from pine2pyne.emitter import convert

ROOT = pathlib.Path(__file__).parents[1]
FIX = ROOT / "tests" / "fixtures"


def conv(src):
    py = convert(src)
    ast.parse(py)   # always valid Python
    return py


def test_example_shape():
    py = conv((ROOT / "examples" / "rsi.pine").read_text())
    assert "@script.strategy('RSI Example', overlay=False" in py
    assert "length: int = input.int(14, 'RSI Length'" in py
    assert "value: Series[float] = ta.rsi(close, length)" in py   # its history is read -> Series
    assert "elif goOut:" in py
    assert 'Color("#FF000080")' in py


def test_command_line_says_what_is_wrong(tmp_path):
    """A script it cannot read ends with exit code 1, one line on stderr and no output file."""
    import subprocess, sys
    run = lambda *a: subprocess.run([sys.executable, "-m", "pine2pyne", *a], capture_output=True, text=True, cwd=ROOT)
    out = tmp_path / "out.py"
    for name, text in [("no_call.pine", "//@version=6\nplot(close)\n"), ("syntax.pine", "//@version=6\nindicator('i')\nx = (1 +\n"),
                       ("lib.pine", "//@version=6\nindicator('i')\nimport a/b/1 as b\nplot(b.f())\n")]:
        (tmp_path / name).write_text(text)
        r = run(str(tmp_path / name), "-o", str(out))
        assert r.returncode == 1 and r.stderr.startswith("error: ") and "Traceback" not in r.stderr, (name, r)
        assert not out.exists()
    r = run(str(tmp_path / "missing.pine"))
    assert r.returncode == 1 and "missing.pine" in r.stderr and "Traceback" not in r.stderr
    r = run("examples/rsi.pine", "-o", str(out))
    assert r.returncode == 0 and "@script.strategy('RSI Example'" in out.read_text()


def test_tv_defaults_per_version():
    v5 = conv("//@version=5\nstrategy('s')\nplot(close)\n")
    assert "default_qty_type=strategy.fixed" in v5 and "initial_capital=1000000" in v5 and "na_bool=True" in v5
    v6 = conv("//@version=6\nstrategy('s', initial_capital=5000)\nplot(close)\n")
    assert v6.count("initial_capital") == 1 and "na_bool" not in v6
    # v6 sizes like PyneCore's defaults (100% of equity): fixed-1 left TP/SL Toolkit with 0 trades vs TV 2527
    assert "default_qty_type" not in v6 and "margin_long" not in v6
    v4 = conv("//@version=4\nstrategy('s')\nplot(close)\n")
    assert "initial_capital=100000," in v4 or v4.rstrip().count("initial_capital=100000)") == 1


def test_v5_and_or_evaluate_both_sides():
    py = conv("//@version=5\nindicator('i')\nc = close > open and close > ta.sma(close, 5)\nplot(c ? 1 : 0)\n")
    assert "_t1 = ta.sma(close, 5)" in py
    py6 = conv("//@version=6\nindicator('i')\nc = close > open and close > ta.sma(close, 5)\nplot(c ? 1 : 0)\n")
    assert "_t1" not in py6


def test_commas_split_statements_but_not_generics():
    py = conv("//@version=6\nindicator('i')\nvar m = map.new<string, float>(), a = 1, b = 2\nplot(a + b)\n")
    assert "map.new()" in py and "a = 1" in py and "b = 2" in py


def test_wrapped_string_and_trailing_comma():
    src = '//@version=6\nindicator("i")\nx = input.int(1, "t", tooltip = "first part\n   second part")\nplot(x)\n'
    assert "first partsecond part" in conv(src)


def test_inputs_inside_expressions_become_params():
    py = conv("//@version=6\nindicator('i')\nlin = input.string('A', 'm', ['A','B']) == 'A'\nplot(lin ? 1 : 0)\n")
    assert "__input_1__: str = input.string(" in py and "lin = (__input_1__ == 'A')" in py


def test_function_named_like_namespace_or_variable():
    src = ("//@version=6\nindicator('i')\nposition(s) =>\n    s == 'a' ? position.top_left : position.top_right\n"
           "atr(n) => ta.atr(n)\natr = atr(14)\nvar t = table.new(position('a'), 1, 1)\nplot(atr)\n")
    py = conv(src)
    assert "def position_fn(s):" in py and "def atr_fn(n):" in py and "atr = atr_fn(14)" in py


def test_when_argument_and_typed_na():
    py = conv("//@version=5\nstrategy('s')\nstrategy.entry('L', strategy.long, when = close > open)\n"
              "var line l = line(na)\nplot(close)\n")
    assert "strategy.entry('L', strategy.long)" in py and "na(Line)" in py


def test_v4_bare_builtins_iff_and_typed_input():
    src = ("//@version=4\nstrategy('s')\nlen = input(14, type=input.integer)\n"
           "x = iff(close > open, sma(close, len), ema(close, 5))\n"
           "strategy.entry('L', true, when=crossover(close, x))\nstrategy.entry('S', long=false)\n"
           "plot(max(x, tr))\n")
    py = conv(src)
    assert "len_: int = input.int(14)" in py
    assert "_iff((close > open), ta.sma(close, len_), ta.ema(close, 5))" in py   # eager, like the v4 function
    assert "def _iff(cond, a, b):" in py
    assert "strategy.entry('L', strategy.long)" in py and "direction=strategy.short" in py
    assert "math.max(x, ta.tr)" in py


def test_v4_user_function_named_like_builtin_is_kept():
    py = conv("//@version=4\nstudy('i')\natr(n) => n * 2\nplot(atr(3))\n")
    assert "ta.atr" not in py


def test_library_import_is_inlined_with_prefixed_names():
    from pine2pyne import libs
    libs.LIB_DIRS.insert(0, FIX / "libs")
    try:
        src = ("//@version=5\nstrategy('s')\nimport someone/mylib/2 as ml\nimport someone/mylib/2 as ta\n"
               "b = ml.Box2.new(1.0)\nb.grow()\nplot(ml.double(close) + ml.smooth(close) + ta.smooth(close) + ta.sma(close, 2))\n")
        py = conv(src)
    finally:
        libs.LIB_DIRS.pop(0)
    assert "def someone_mylib_2__double(x" in py and "class someone_mylib_2__Box2" in py
    assert "someone_mylib_2__LEN = 3" in py                     # constant the functions use is kept
    assert "someone_mylib_2__double(close)" in py
    assert "ta.sma(close, 2)" in py                             # alias spelling a builtin: other members stay builtin
    assert py.count("plot(") == 1                               # library demo code dropped


def test_v4_variable_named_like_builtin_still_calls_builtin():
    py = conv("//@version=4\nstudy('i')\natr = close > open ? atr(14) : tr\nplot(atr)\n")
    assert "atr = (ta.atr(14) if (close > open) else ta.tr)" in py


def test_v4_positional_input_type():
    py = conv("//@version=4\nstudy('i')\nx = input(5, 'x', input.integer, minval=1)\nplot(x)\n")
    assert "x: int = input.int(5, 'x', minval=1)" in py


def test_overloaded_functions_get_overload_decorator():
    src = ("//@version=5\nindicator('i')\nf(int x) => x + 1\nf(string x) => x + 'a'\nplot(f(1))\n")
    py = conv(src)
    assert py.count("@overload") == 2 and "from pynecore.core.overload import overload" in py


def test_shadowed_namespace_constructor_and_ticker():
    src = ("//@version=5\nstrategy('s')\nf() =>\n    var ticker = syminfo.ticker\n    array = 1\n    ticker\n"
           "g() =>\n    a = array.new_string()\n    a\nh = request.security(ticker.heikinashi(syminfo.tickerid), '30', close)\n"
           "on = input.bool(true, 'on')\nc = input.color(color.red, 'c', active = on)\nplot(h)\n")
    py = conv(src)
    assert "array.new_string()" in py and "method_call('new_string'" not in py
    assert "ticker.heikinashi(syminfo.tickerid)" in py
    assert "active=" not in py


def test_tuple_from_switch_indexed_later_is_series():
    src = ("//@version=5\nindicator('i')\n[a, b] = switch true\n    true => [high, low]\n    => [close, open]\n"
           "plot(b[1])\n")
    py = conv(src)
    assert "b: Series[float] = _t1[1]" in py


def test_v4_offset_positional_when_label_styles_and_strategy_consts():
    src = ("//@version=4\nstrategy('x', default_qty_type=Q)\nQ = strategy.fixed\nx = offset(close, 2)\n"
           "strategy.close_all(close > open, comment='c')\nstrategy.close('L', close < open)\n"
           "l = label.new(bar_index, high, style=label.style_labelup)\n[a, b, c] = dmi(14, 14)\nplot(x)\n")
    py = conv(src)
    assert "\nQ = strategy.fixed\n" in py                      # module level: the declaration uses it
    assert "x = close[2]" in py
    assert "if (close > open):\n        strategy.close_all(comment='c')" in py
    assert "if (close < open):\n        strategy.close('L')" in py
    assert "label.style_label_up" in py and "ta.dmi(14, 14)" in py


def test_switch_case_needing_hoist_nests_else():
    src = ("//@version=5\nindicator('i')\nvar float a = na\nswitch\n    close > open and na(a) =>\n        a := 1\n"
           "    close < open and na(a) =>\n        a := 2\nplot(a)\n")
    py = conv(src)
    assert "    else:\n        _t2 = na(a)\n        if ((close < open) and _t2):" in py


def test_bool_of_na_is_false():
    py = conv("//@version=6\nindicator('i')\nph = ta.pivothigh(5, 5)\nb = bool(ph) ? 1 : 0\nplot(b)\n")
    assert "_pine_bool(ph)" in py and "return False if na(x) else bool(x)" in py


def test_function_named_like_type():
    src = ("//@version=5\nindicator('i')\ntype data\n    float x = 0\ndata(float v) =>\n    var d = data.new(v)\n    d.x\n"
           "plot(data(close))\n")
    py = conv(src)
    assert "def data_fn(v" in py and "data.new(v)" in py and "plot(data_fn(close))" in py


def test_bool_series_history_is_bool_not_float():
    # Series[float] history before bar 0 is a native nan, truthy in ta.barssince (AlphaTrend 44808 -> 46199 = TV)
    py = conv("//@version=5\nstrategy('s')\nb = ta.crossover(close, open)\nk = ta.barssince(b[1])\nplot(k)\n")
    assert "b: Series[bool] = ta.crossover(close, open)" in py


def test_v6_lazy_and_calls_history_only_function_every_bar():
    # PyneCore gives a conditionally called top-level function its own close[i] history; TV uses the chart's
    # (Fibonacci 5 Candles 7547 -> 681 trades = TV). Stateful functions stay lazy.
    src = ("//@version=6\nstrategy('s')\ngreen(i) => close[i] > open[i]\nema_up() => ta.ema(close, 5) > close\n"
           "bull = green(0) and green(1) and ema_up()\nplot(bull ? 1 : 0)\n")
    py = conv(src)
    assert "_t1 = green(1)" in py and "and green(1)" not in py and "and ema_up())" in py


def test_tuple_decl_takes_first_items_of_longer_tuple():
    # [a, b] = f() where f returns 3 values compiles on TV (Breaks and Retests: ValueError -> match)
    src = ("//@version=5\nindicator('i')\nf(x) =>\n    if x > 0\n        [x, x + 1, x + 2]\n    else\n        [x, x, x]\n"
           "[a, b] = f(close)\nplot(a + b)\n")
    py = conv(src)
    assert "a, b, *_ = f(close)" in py


def test_ict_library_method_as_function_chart_point_copy_and_label_all():
    # ICT Master Suite: R0039 / NameError / AttributeError -> match
    from pine2pyne import libs
    libs.LIB_DIRS.insert(0, FIX / "libs")
    try:
        py = conv("//@version=5\nstrategy('s')\nimport someone/mylib/2 as ml\nb = ml.Box2.new(1.0)\nc = ml.grow(b)\n"
                  "var chart.point p = chart.point.now(close)\nq = p.copy()\nn = label.all.size()\nplot(n)\n")
    finally:
        libs.LIB_DIRS.pop(0)
    assert "c = grow(b)" in py and "chart.point.copy(p)" in py and "array.size(label.all)" in py


def test_block_local_does_not_alias_a_later_global():
    # KSR Strategy: `l = label.new` in an if block, later global `l = ema(low)` fed to security (P0020)
    py = conv("//@version=4\nstrategy('s')\nif close > open\n    l = label.new(bar_index, na, 'x')\n"
              "l = ema(low, 8)\nplot(security(syminfo.tickerid, 'D', l))\n")
    assert "l__s" in py and "request.security(syminfo.tickerid, 'D', l)" in py


def test_block_of_only_var_decls_keeps_a_body():
    # Accurate BUY & SELL: `if c` + only `var x = ...` -> PyneCore hoists it, "empty body on If" (I0004)
    py = conv("//@version=4\nstrategy('s')\nif close > open\n    var t = 'x'\nplot(close)\n")
    assert py.split("if (close > open):")[1].split("\n")[2].strip() == "pass"
    # same script: v4 bare earnings()/dividends() are request.* in v5 ('module' object is not callable)
    py = conv("//@version=4\nstrategy('s')\ne = earnings(syminfo.tickerid, earnings.actual)\nplot(e)\n")
    assert "request.earnings(syminfo.tickerid, earnings.actual)" in py


def test_v4_rsi_of_two_series_is_the_ratio_form():
    # Death To The Bear: rsi(upper_s, lower_s) = MFI ratio form; ta.rsi raised R0006 (length na)
    py = conv("//@version=4\nstrategy('s')\nu = sum(volume, 14)\nd = sum(volume, 7)\n"
              "plot(rsi(u, d) + rsi(close, 14))\n")
    assert "(100 - (100 / (1 + (u / d))))" in py and "ta.rsi(close, 14)" in py


def test_v4_compare_with_na_is_na_check():
    # Turtle System: `longLevel == na` on a string is true in TV (1 -> 502 trades = TV)
    py = conv("//@version=4\nstrategy('s')\nstring s = na\nb = s == na ? 1 : 0\nc = na != s\nplot(b)\n")
    assert "na(s)" in py and "(not na(s))" in py and "== na" not in py


def test_one_name_tuple_decl_unpacks():
    # Inside Bar Strategy: [insideBar] = InsideBar(n) kept the list -> always truthy (2076 vs TV 626 trades)
    py = conv("//@version=4\nstrategy('s')\nf(n) =>\n    x = close > open\n    [x]\n[b] = f(1)\nplot(b ? 1 : 0)\n")
    assert "b, = f(1)" in py


def test_unused_import_needs_no_library_source():
    # Enhanced OB Retest: `import TradingView/Strategy/3` never referenced; source not obtainable
    py = conv("//@version=5\nimport NoSuchUser/NoSuchLib/3\nstrategy('s')\nplot(close)\n")
    assert "NoSuchLib" not in py


def test_user_method_named_like_array_builtin_is_called_directly():
    # Divergence Strategy [Trendoscope]: Zigzag lib `method unshift(array<Pivot> arr, Pivot val, int maxItems)`;
    # PyneCore's method_call prefers the builtin on a list ("unshift() takes 2 positional arguments")
    py = conv("//@version=5\nstrategy('s')\nmethod unshift(array<float> arr, float val, int maxItems) =>\n"
              "    arr.unshift(val)\n    if arr.size() > maxItems\n        arr.pop()\n"
              "var a = array.new<float>()\na.unshift(close, 5)\nplot(a.size())\n")
    assert "unshift(a, close, 5)" in py and "method_call(unshift, arr, val)" in py


def test_udt_field_named_like_python_builtin_matches_its_access():
    # Trendoscope Drawing lib: field `object` was declared object_ but read as this.object (AttributeError)
    py = conv("//@version=5\nstrategy('s')\ntype L\n    line object\nf(this) =>\n    this.object.delete()\n"
              "plot(close)\n")
    assert "    object: Line = na" in py and "this.object" in py


def test_v4_and_right_ternary_with_calls_runs_every_bar():
    # VWAP and BB [EEMANI]: `cond and (opt == "BB" ? f(10, x) : g(10, y))` called f only when cond (16 vs TV 235 trades)
    py = conv("//@version=4\nstrategy('s')\nf(n) =>\n    close[n] > close\nopt = input('BB')\n"
              "c = close > open and (opt == 'BB' ? f(1) : f(2))\nplot(c ? 1 : 0)\n")
    assert "_t1 = (f(1) if (opt == 'BB') else f(2))" in py and "and _t1" in py


def test_v4_entry_direction_as_int():
    # Profit Maximizer: strategy.entry("long", 1) / ("short", 0) — v4 bool `long` given as 1/0
    py = conv("//@version=4\nstrategy('s')\nstrategy.entry('l', 1, when=close > open)\n"
              "strategy.entry('s', 0, when=close < open)\n")
    assert "strategy.entry('l', strategy.long)" in py and "strategy.entry('s', strategy.short)" in py
    # Amazing scalper: with a positional qty the raw 0/1 stays (TV = PyneCore's reading, 8 trades)
    py = conv("//@version=4\nstrategy('s')\nstrategy.entry('s', 0, 1000, when=close < open)\n")
    assert "strategy.entry('s', 0, 1000)" in py


def test_v4_positional_input_default_beats_defval_kw():
    # robotrading ZZ-8: needshort = input(false, defval = true) is false on TV v4 (2093 -> 1059 trades = TV)
    py = conv("//@version=4\nstrategy('s')\nns = input(false, defval = true, title = 'Short')\nplot(ns ? 1 : 0)\n")
    assert "input(False, title='Short')" in py


def test_function_ending_in_a_loop_returns_its_last_value():
    # cRSI + Waves: filterSignal ends in `for ... x := ...` -> returned na, every signal false (0 vs TV 691 trades)
    py = conv("//@version=4\nstrategy('s')\nf(flag, n) =>\n    x = flag\n    for i = 1 to n\n"
              "        x := x and x[i] ? false : x\ns = f(close > open, 3)\nplot(s ? 1 : 0)\n")
    body = py.split("def f(")[1].split("\n\n")[0]
    assert "return na" not in body and "= x" in body and "return _t" in body


def test_input_enum_is_annotated_with_its_enum_type():
    # Template Trailing (2026-11-18): `fastMaType: float = input.enum(...)` left the type pass unable to
    # pin f(int)/f(float) overloads -> runtime picked f(float) for an int (Pine int is a double at runtime),
    # whose f(math.ceil(len)) re-selected itself: RecursionError
    py = conv("//@version=6\nindicator('i')\nenum K\n    a = 'A'\n    b = 'B'\n"
              "k = input.enum(K.a, 'k')\nplot(k == K.a ? 1 : 0)\n")
    assert "k: K = input.enum(" in py


def test_unaliased_library_used_only_through_methods_is_inlined(tmp_path, monkeypatch):
    # Template Trailing (2026-11-18): `import jason5480/math_utils/11` has no alias reference, only
    # `x.ceil(digits)` -> was skipped as unused, leaving PyneCore a builtin 'ceil' of unknown type
    d = tmp_path / "u" / "mu"; d.mkdir(parents=True)
    (d / "1.pine").write_text("//@version=6\nlibrary('mu')\nexport method ceil(float this, int p) =>\n"
                              "    math.ceil(this * math.pow(10, p)) / math.pow(10, p)\n")
    from pine2pyne import libs
    monkeypatch.setattr(libs, "LIB_DIRS", [tmp_path])
    py = conv("//@version=6\nimport u/mu/1\nstrategy('s')\nplot((close * 1.5).ceil(2))\n")
    assert "def ceil(this: float" in py and "method_call('ceil'" not in py
    # a library never used, by name or by method, still needs no source
    assert "NoSuchLib" not in conv("//@version=6\nimport NoSuch/NoSuchLib/3\nstrategy('s')\nplot(close)\n")


def test_builtin_call_keeps_its_name_next_to_a_same_named_user_method():
    # Template Trailing (2026-11-18): string_utils `method fill(string this, int size)` got renamed fill_fn,
    # and the builtin `fill(plot1=..., plot2=...)` was sent to it: R0032 cannot take the arguments
    py = conv("//@version=6\nindicator('i')\nmethod fill(string this, int size) =>\n    this\n"
              "fill = 1\np1 = plot(close)\np2 = plot(open)\nfill(plot1 = p1, plot2 = p2, color = color.red)\n"
              "plot('ab'.fill(3) == 'ab' ? fill : 0)\n")
    assert "fill_fn(plot1" not in py and "fill(plot1=p1" in py
    assert "fill_fn, 'ab', 3)" in py or "fill_fn('ab', 3)" in py


def test_methods_returning_this_are_annotated_through_mutual_recursion():
    # Template Trailing (2026-11-18): chrono_utils `init`/`from_sess_string` return `this` through each other;
    # PyneCore could not type that cycle, an array.push of the result suppressed every overload pin of the module
    py = conv("//@version=6\nindicator('i')\ntype R\n    int a = 0\n"
              "method init(R this, int a) =>\n    this.a := a\n    this\n"
              "method init(R this) =>\n    this.init(0)\n"
              "method parse(R this, string s) =>\n    init(this, str.length(s))\n"
              "method size(R this) =>\n    this.a\n"
              "var arr = array.new<R>()\narr.push(R.new().parse('ab'))\nplot(arr.size())\n")
    assert "def init(this: R, a: int) -> R:" in py and "def init(this: R) -> R:" in py
    assert "def parse(this: R, s: str) -> R:" in py
    assert "def size(this: R) -> R" not in py   # returns an int


def test_v4_security_bool_lookahead_and_gaps_become_barmerge():
    # BTC bot (2026-11-18): v4 `security(t, "W", close[1], lookahead=true)` passed True; PyneCore only turns
    # lookahead on for barmerge.lookahead_on, so the pivot read the week before last (28175/28498 bars wrong)
    py = conv("//@version=4\nstrategy('s')\na = security(syminfo.tickerid, 'W', close[1], lookahead=true)\n"
              "b = security(syminfo.tickerid, 'D', close, true, false)\nplot(a + b)\n")
    assert "lookahead=barmerge.lookahead_on" in py and "lookahead=True" not in py
    assert "barmerge.gaps_on, barmerge.lookahead_off" in py


def test_v4_v5_exit_absolute_level_replaces_tick_offset():
    # 888 BOT / Yesterday's High (2026-11-18): Pine v4/v5 strategy.exit uses `limit` instead of `profit` (and `stop`
    # instead of `loss`, `trail_price` instead of `trail_points`) whenever the absolute one is not na; v6 keeps
    # both and fills on whichever is reached first, which is what PyneCore's runtime does
    for v in (4, 5):
        py = conv(f"//@version={v}\nstrategy('s')\nstrategy.exit('x', 'L', profit = 100, limit = close * 1.1, "
                  "loss = 50, stop = low)\nplot(close)\n")
        assert "profit=(na if not na(_t" in py and "loss=(na if not na(_t" in py, py
    py6 = conv("//@version=6\nstrategy('s')\nstrategy.exit('x', 'L', profit = 100, limit = close * 1.1)\nplot(close)\n")
    assert "profit=100" in py6   # v6: both stay live


def test_input_positional_default_beats_defval_keyword_in_v5():
    # UAlgo Trend Signals (2026-11-18): input.int(14, title=..., defval=10) is 14 on TV (as in v4); taking defval
    # gave 1267 trades vs TV 1206, the positional values give TV's -8331.98 / 1206 exactly
    py = conv("//@version=5\nstrategy('s')\nn = input.int(14, title='ATR', defval=10)\nplot(ta.atr(n))\n")
    assert "input.int(14, title='ATR')" in py and "defval=10" not in py


def test_v4_v5_const_int_division_truncates():
    # cRSI + Waves (2026-11-18): `maxSellOrderSize = 10` ... `sellSize < maxSellOrderSize/3` is 10/3 = 3 on TV
    # (v4/v5: dividing two const ints is integer division; v6 always fractional). 3.24 >= 3 sells 3 contracts.
    # Not for input/series values (Profit Maximizer `2/(length+1)` with an input length stays fractional).
    py = conv("//@version=4\nstrategy('s')\nm = 10\nlength = input(14)\nx = close < m/3 ? 1 : 0\n"
              "y = 2/(length+1)\nplot(x + y)\n")
    assert "int((m / 3))" in py or "int(m / 3)" in py
    assert "(2 / (length + 1))" in py
    py6 = conv("//@version=6\nindicator('i')\nm = 10\nplot(close < m/3 ? 1 : 0)\n")
    assert "int(" not in py6.split("def main")[1].split("plot")[0] or "(m / 3)" in py6


def test_while_condition_needing_hoist_reevaluates_each_iteration():
    """v5 `and` evaluates both sides, so a call in a while condition is hoisted — it must be recomputed every iteration
    (and after `continue`), not once before the loop. Was ConvertError."""
    src = ("//@version=5\nindicator('w')\nvar arr = array.new_float()\narray.push(arr, close)\nk = array.size(arr) - 1\n"
           "cnt = 0\nwhile k >= 0 and array.get(arr, k) >= close * 0.99\n    k -= 1\n    if k == 5\n        continue\n"
           "    cnt += 1\nplot(cnt)\n")
    py = conv(src)
    assert ("    while True:\n        _t1 = array.get(arr, k)\n        if not (((k >= 0) and (_t1 >= (close * 0.99)))):\n"
            "            break\n") in py
