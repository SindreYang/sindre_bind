"""Native research optimization algorithms, independently loaded on demand."""
from importlib import import_module

__all__ = ['gco', 'trws', 'qpbo', 'lsa_tr', 'region_push_relabel', 'srmp', 'touch_expand', 'GCO', 'GraphCut', 'OptimizationResult']


def __getattr__(name):
    if name in ('gco', 'trws', 'qpbo', 'lsa_tr', 'region_push_relabel', 'srmp', 'touch_expand'):
        value = import_module(f'.{name}', __name__)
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
