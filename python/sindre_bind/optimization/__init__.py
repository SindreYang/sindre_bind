"""Native research optimization algorithms, independently loaded on demand."""
from importlib import import_module

__all__ = ['gco', 'GCO', 'GraphCut', 'OptimizationResult']


def __getattr__(name):
    if name == 'gco':
        value = import_module('.gco', __name__)
    elif name == 'GCO':
        value = import_module('.gco', __name__).GCO
    elif name in ('GraphCut', 'OptimizationResult'):
        value = getattr(import_module('.pairwise', __name__), name)
    else:
        raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
