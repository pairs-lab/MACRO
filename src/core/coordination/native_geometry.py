"""C++ geometry kernels (A*, Dijkstra trees, clearance prefixes and margins).

Prediction and candidate selection stay in Python.
"""
try:
    import _grid_geometry_native as _native
except ImportError as error:
    raise ImportError(
        "Build the C++ geometry module: pip install --no-build-isolation ./native/grid_geometry"
    ) from error

REVISION = "grid-geometry-v7"
if _native.revision != REVISION:
    raise ImportError(
        f"C++ geometry module is {_native.revision}, expected {REVISION}; rebuild it with "
        "pip install --force-reinstall --no-build-isolation ./native/grid_geometry")


def backend():
    return _native


def backend_info():
    return {"backend": "cpp", "revision": _native.revision}


_PREPARED_GRIDS = {}


def prepared_grid(free_cells):
    """Process-wide immutable native adjacency for a static navigation set.

    Content-keyed and bounded; obstacles and goals are never embedded, so a
    prepared grid only removes the per-call rebuild of the free set.
    """
    signature = frozenset(free_cells)
    grid = _PREPARED_GRIDS.get(signature)
    if grid is None:
        if len(_PREPARED_GRIDS) >= 8:
            _PREPARED_GRIDS.clear()
        grid = _PREPARED_GRIDS[signature] = _native.prepare_grid(signature)
    return grid
