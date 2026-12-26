"""Compatibility entry point for the MiniLLMLab CLI."""

from minillmlab.cli import SID_MODULES as SID_MODULES, build_parser as build_parser, main as main

if __name__ == "__main__":
    raise SystemExit(main(prog="minionerec"))
