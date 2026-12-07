"""Injected via PYTHONPATH so llm_optimizer.py runs on the container's Python 3.8.

Its only 3.9+ runtime dependency is argparse.BooleanOptionalAction (one use);
we backport it here. Everything else is 3.8-safe thanks to
`from __future__ import annotations`. This avoids rebuilding the image with a
newer Python just for one argparse feature.
"""
import argparse

if not hasattr(argparse, "BooleanOptionalAction"):
    class BooleanOptionalAction(argparse.Action):
        def __init__(self, option_strings, dest, default=None, type=None,
                     choices=None, required=False, help=None, metavar=None):
            _opts = []
            for opt in option_strings:
                _opts.append(opt)
                if opt.startswith("--"):
                    _opts.append("--no-" + opt[2:])
            if help is not None and default is not None and default is not argparse.SUPPRESS:
                help += " (default: %(default)s)"
            super().__init__(option_strings=_opts, dest=dest, nargs=0,
                             default=default, type=type, choices=choices,
                             required=required, help=help, metavar=metavar)

        def __call__(self, parser, namespace, values, option_string=None):
            if option_string in self.option_strings:
                setattr(namespace, self.dest, not option_string.startswith("--no-"))

        def format_usage(self):
            return " | ".join(self.option_strings)

    argparse.BooleanOptionalAction = BooleanOptionalAction
