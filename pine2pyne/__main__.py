"""pine2pyne CLI:  python -m pine2pyne script.pine [-o script.py]"""
import argparse
import pathlib
import sys

from .emitter import ConvertError, convert
from .lexer import PineSyntaxError


def main():
    ap = argparse.ArgumentParser(prog="pine2pyne", description="Converts a Pine script to Python for PyneCore.")
    ap.add_argument("src", help="the .pine file")
    ap.add_argument("-o", "--out", help="file to write (default: the screen)")
    a = ap.parse_args()
    src = pathlib.Path(a.src)
    try:
        py = convert(src.read_text(encoding="utf-8"), src.name)
        if a.out:
            pathlib.Path(a.out).write_text(py, encoding="utf-8")
        else:
            sys.stdout.write(py)
    except (ConvertError, PineSyntaxError, OSError, UnicodeDecodeError) as e:
        sys.exit(f"error: {src}: {e}")


if __name__ == "__main__":
    main()
