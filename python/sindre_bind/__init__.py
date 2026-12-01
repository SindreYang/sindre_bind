"""Python and C++ utilities, loaded independently on first access."""
from importlib import import_module

__version__ = '1.1.0'
__all__ = ['crypto', 'optimization', 'gco', 'meshfix', 'mmgs', 'xatlas', 'lkh', 'densecrf', 'instant_meshes']


def __getattr__(name):
    if name in __all__:
        module = import_module(f'.{name}', __name__)
        globals()[name] = module
        return module
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


def __dir__():
    return sorted(set(globals()) | set(__all__))
