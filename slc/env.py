"""Environments: a chain of frames mapping names to values.

An environment is immutable. `extend` returns a new environment whose
parent is the old one, so closures can safely capture the environment
they were created in.
"""
from __future__ import annotations
from typing import Any, Optional


class UnboundVariable(Exception):
    pass


class Env:
    def __init__(self, bindings: Optional[dict] = None, parent: Optional["Env"] = None):
        self._bindings = dict(bindings or {})
        self._parent = parent

    def lookup(self, name: str) -> Any:
        env = self
        while env is not None:
            if name in env._bindings:
                return env._bindings[name]
            env = env._parent
        raise UnboundVariable(name)

    def extend(self, name: str, value: Any) -> "Env":
        return Env({name: value}, parent=self)

    def items(self) -> list[tuple[str, Any]]:
        """Visible bindings, innermost first (shadowed names are skipped)."""
        seen, out, env = set(), [], self
        while env is not None:
            for k, v in env._bindings.items():
                if k not in seen:
                    seen.add(k)
                    out.append((k, v))
            env = env._parent
        return out

    def __repr__(self):
        frames, env = [], self
        while env is not None:
            frames.append(", ".join(f"{k}={v}" for k, v in env._bindings.items()))
            env = env._parent
        return "Env[" + " | ".join(frames) + "]"


EMPTY = Env()
