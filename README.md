# pine2pyne — Pine Script to Python

Converts a [Pine Script](https://www.tradingview.com/pine-script-docs/) file (v4, v5 or v6), the language of TradingView, to Python that runs in [PyneCore](https://github.com/PyneSys/pynecore). It works on your own computer: no account, no key, and the script is not sent anywhere.

```
script.pine  →  pine2pyne (this project)  →  script.py  →  PyneCore runs it on your price data
```

PyneCore is a separate open-source project by PyneSys (Apache-2.0), which also offers its own converter as an online service. This project is not connected with PyneSys or TradingView.

## Try it
Needed: Python 3.11 or newer.
```bash
git clone https://github.com/nsjokt/pine2pyne && cd pine2pyne
python3 -m venv .venv && . .venv/bin/activate
pip install -e . 'pynesys-pynecore[cli]'

pine2pyne examples/rsi.pine -o rsi.py     # convert
pyne run "$PWD/rsi.py" demo               # run it on PyneCore's sample data; answer y when it asks to create a folder
```
The results are in `workdir/output/`: the plotted values, the list of trades and the summary. Instead of `demo` give the full path of your own CSV (columns `time,open,high,low,close,volume`).

From Python:
```python
from pine2pyne.emitter import convert
python_source = convert(open("script.pine").read())
```

## What it does with your script
```pine
goIn = ta.crossover(value, lower)
if goIn
    strategy.entry("Long", strategy.long)
```
becomes
```python
goIn = ta.crossover(value, lower)
if goIn:
    strategy.entry('Long', strategy.long)
```
The names stay, so the result can be read next to the original. The work is in what looks the same but is not: whether both sides of `and` are calculated, how the versions divide whole numbers, what is remembered from bar to bar, and the defaults that changed between v4, v5 and v6.

A script that imports a library needs the library's source: save it as `libs/<user>/<library>/<version>.pine`, or in a folder named by `PINE2PYNE_LIBS`.

## How well it matches TradingView
PyneSys publishes what TradingView reported for a set of open scripts. 454 of them were converted with this project and run on the same bars (BTCUSDT, 30 minutes) with the official PyneCore 6.18.3. "Same" means that the net profit differs by no more than 2%, or by no more than 1.0.

| Pine version | Same as TradingView |
|---|---|
| v4 | 175 of 197 |
| v5 | 154 of 171 |
| v6 | 82 of 86 |
| all | **411 of 454** (measured 2026-12-31) |

Of the other 43, 25 gave another result, 12 did not run to the end (some need prices of other symbols), and 6 could not be compared fully because the published result is missing or covers only part of the trades. The scripts belong to their authors and are not in this repository.

## Limits
- Not every script works. Pine it cannot read ends the conversion with an error; a function that PyneCore does not have stops the script when it runs. Compare a result with TradingView before you rely on it.
- Scripts that need prices of other symbols need those prices from you.
- A converted strategy has the same rules as the original. That says nothing about whether it makes money. This is not investment advice.

## Where it comes from
It was written for [auto-trader-rs](https://github.com/nsjokt/auto-trader-rs), an automated trading program (paper trading only), to run Pine strategies without copying their rules by hand. The Python version was the reference its Rust version had to equal, trade for trade. That program now converts Pine to Rust directly and no longer uses this one. pine2pyne stays useful wherever you want Pine in Python.

## Working on it
```bash
pip install -e '.[test]'
pytest
```
`lexer.py` and `parser.py` read Pine, `v4.py` brings old scripts to the present names, `libs.py` puts imported libraries in, `scopes.py` sorts out names, `emitter.py` writes the Python. Each test is a piece of Pine that once came out wrong.

License: MIT.
