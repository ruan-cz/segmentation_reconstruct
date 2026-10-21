"""Named public fitting parameters, with a legacy NumPy view for numeric kernels.

Cone half angles are radians. Array/slice access is a compatibility boundary;
new consumers should use the named fields. Low-level numerical solvers retain
their compact vectors internally.
"""

import copy
import numpy as np


FIELDS = {
    'Plane': (('normal', 3), ('offset', 1)),
    'Cylinder': (('axis_point', 3), ('axis', 3), ('radius', 1)),
    'Sphere': (('center', 3), ('radius', 1)),
    'Cone': (('apex', 3), ('axis', 3), ('half_angle', 1)),
    'Torus': (('center', 3), ('axis', 3), ('major_radius', 1), ('minor_radius', 1)),
    'ExtrusionDirection': (('axis', 3),),
}


class FittingParameters(dict):
    """A dictionary; legacy vector access does not include spline geometry."""

    def __array__(self, dtype=None, copy=None):
        kind = dict.__getitem__(self, 'type')
        fields = FIELDS.get(kind, (('axis', 3),))
        values = np.concatenate([np.asarray(dict.__getitem__(self, name), dtype=float).reshape(-1)
                                 for name, _ in fields])
        return np.array(values, dtype=dtype, copy=True) if copy else np.asarray(values, dtype=dtype)

    def __getitem__(self, key):
        if isinstance(key, (int, np.integer, slice)):
            return np.asarray(self)[key]
        return super().__getitem__(key)

    @property
    def shape(self):
        return np.asarray(self).shape

    @property
    def size(self):
        return np.asarray(self).size

    def squeeze(self, *args, **kwargs):
        return np.asarray(self).squeeze(*args, **kwargs)

    def reshape(self, *args, **kwargs):
        return np.asarray(self).reshape(*args, **kwargs)

    def tolist(self):
        """Legacy numeric serialization; use as_dict() for complete geometry."""
        return np.asarray(self).tolist()

    def copy(self):
        return copy.deepcopy(self)

    def as_dict(self):
        def convert(value):
            if isinstance(value, np.ndarray):
                return value.tolist()
            if isinstance(value, np.generic):
                return value.item()
            if isinstance(value, dict):
                return {key: convert(item) for key, item in value.items()}
            return value
        return convert(self)


def named_parameters(kind, values):
    if isinstance(values, dict):
        result = FittingParameters(copy.deepcopy(values))
        for name, value in list(result.items()):
            if isinstance(value, list):
                result[name] = np.asarray(value)
        result['type'] = kind
        return result
    values = np.asarray(values, dtype=float).reshape(-1)
    result = FittingParameters(type=kind)
    start = 0
    for name, count in FIELDS[kind]:
        value = values[start:start+count]
        result[name] = float(value[0]) if count == 1 else value.copy()
        start += count
    result['valid'] = bool(np.isfinite(values).all())
    return result


def parameters_valid(params):
    if isinstance(params, dict):
        if not params.get('valid', True):
            return False
        return all(np.isfinite(value).all() for value in params.values()
                   if isinstance(value, (np.ndarray, int, float, np.number)))
    return bool(np.isfinite(params).all())
