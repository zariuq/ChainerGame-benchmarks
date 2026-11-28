"""Reasoners from outside the harness, named on the command line.

    supplynet run --stage scale --backend-class my_module:MyBackend --backend-path DIR --backend-arg budget_mode=\\"anytime\\"

The class is imported from ``MODULE`` (after the ``--backend-path`` directories
are put first on ``sys.path``) and constructed with the ``--backend-arg``
keyword arguments, each read as JSON when it parses and as a string otherwise.
It implements the same protocol as the harness's own backends: ``name``,
``begin(network, rates, history)``, ``beliefs(observation, keys, budget)``
returning a dict from key to probability (a ``game.Bounded`` value adds an
interval), ``resolve(period, observation)``, and optionally ``summary()`` and
``close()``.
"""

from __future__ import annotations

import importlib
import json
import sys


class Outside:
    """Delegates the backend protocol to a reasoner from outside the harness.
    Its own summary is recorded under ``backend_summary``, so it never
    overwrites the harness's fields."""

    OPTIONAL = ("decisions", "tell_back", "withdraw")  # protocol calls a reasoner may offer, passed on when it does

    def __init__(self, inner):
        self.inner = inner
        self.name = getattr(inner, "name", type(inner).__name__)

    def __getattr__(self, name):
        # Only the optional calls the reasoner itself offers; never the harness's privilege.
        if name in Outside.OPTIONAL and hasattr(self.inner, name):
            return getattr(self.inner, name)
        raise AttributeError(name)

    def begin(self, *args, **kwargs):
        return self.inner.begin(*args, **kwargs)

    def beliefs(self, *args, **kwargs):
        return self.inner.beliefs(*args, **kwargs)

    def resolve(self, *args, **kwargs):
        return self.inner.resolve(*args, **kwargs)

    def summary(self) -> dict:
        return {"backend_summary": self.inner.summary()} if hasattr(self.inner, "summary") else {}

    def close(self) -> None:
        if hasattr(self.inner, "close"):
            self.inner.close()


def keyword_arguments(items: list[str]) -> dict:
    """``KEY=VALUE`` items as keyword arguments; a value is JSON when it parses."""
    kwargs = {}
    for item in items:
        key, separator, text = item.partition("=")
        if not separator or not key:
            raise ValueError(f"--backend-arg takes KEY=VALUE, not {item!r}")
        try:
            kwargs[key] = json.loads(text)
        except json.JSONDecodeError:
            kwargs[key] = text
    return kwargs


def load(spec: str, paths: list[str] = (), args: list[str] = ()) -> Outside:
    """The reasoner ``MODULE:CLASS``, constructed with ``args``."""
    module_name, separator, class_name = spec.partition(":")
    if not separator or not module_name or not class_name:
        raise ValueError(f"--backend-class takes MODULE:CLASS, not {spec!r}")
    for path in reversed(list(paths)):
        if path not in sys.path:
            sys.path.insert(0, path)
    backend_class = getattr(importlib.import_module(module_name), class_name)
    return Outside(backend_class(**keyword_arguments(list(args))))
