"""Compatibility import for the original GCO package.

New code should import from sindre_bind.optimization.gco.
The native module is loaded only once, even through the legacy path.
"""
import sys
from importlib import import_module

_impl = import_module('sindre_bind.optimization.gco')
sys.modules[__name__ + '.gco'] = import_module('sindre_bind.optimization.gco.gco')
sys.modules[__name__] = _impl
