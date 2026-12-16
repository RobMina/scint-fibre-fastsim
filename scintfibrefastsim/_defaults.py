"""Deprecation of experiment defaults in generic configuration classes.

Some generic configuration dataclasses still carry one experiment's values as field defaults (``SiPMConfig``,
``FrontEndConfig``: the Mu2e CRV values). Those values now live in :mod:`scintfibrefastsim.presets`. For one release
the defaults stay, but constructing such a class without passing every experiment-valued field emits a
``DeprecationWarning`` that names the preset to start from; the next release makes those fields required.

A full construction (every listed field passed), ``dataclasses.replace`` of a preset and ``copy`` do not warn.
"""
from __future__ import annotations

import dataclasses
import functools
import warnings


def warn_implicit_defaults(preset: str, fields: tuple[str, ...]):
    """Class decorator: warn when any of ``fields`` is left to its default at construction.

    ``preset`` is the dotted name of the preset holding the same values (for the message).
    """

    def wrap(cls):
        names = tuple(f.name for f in dataclasses.fields(cls) if f.init)
        unknown = set(fields) - set(names)
        if unknown:
            raise TypeError(f"{cls.__name__} has no init fields {sorted(unknown)}")
        watched = frozenset(fields)
        init = cls.__init__

        @functools.wraps(init)
        def __init__(self, *args, **kwargs):
            given = set(names[:len(args)]) | set(kwargs)
            missing = [n for n in names if n in watched and n not in given]
            if missing:
                warnings.warn(
                    f"{cls.__name__}() with implicit experiment defaults ({', '.join(missing)}) is deprecated; "
                    f"start from {preset} (dataclasses.replace({preset.rsplit('.', 1)[-1]}, ...)). "
                    "These fields become required in the next release.",
                    DeprecationWarning, stacklevel=2)
            init(self, *args, **kwargs)

        cls.__init__ = __init__
        cls.__deprecated_default_fields__ = tuple(fields)
        return cls

    return wrap
