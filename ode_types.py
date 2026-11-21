from _collections_abc import Callable
from typing import TypeAlias
import numpy as np

# Ints
int_t = np.int64
int_arg_t: TypeAlias = int | np.signedinteger

# Floats
real_t = np.float64
real_arg_t: TypeAlias = float | np.floating

# Scalar type
scalar_t: TypeAlias = int | float | np.signedinteger | np.floating
SCALAR_TYPES = (int, float, np.signedinteger, np.floating)


def is_scalar(val: object) -> bool:
    return type(val) in (int, int_t, float, real_t)


# 1D np array of real_t
np_1D_real_arr = np.ndarray[tuple[int], np.dtype[real_t]]

# 2D np array of real_t
np_2D_real_arr = np.ndarray[tuple[int, int], np.dtype[real_t]]

# Type of function f for ODEs of form y' = f(t, y(t))
f_type = Callable[
    [
        real_t,
        np_1D_real_arr,
    ],
    np_1D_real_arr,
]

# Type of function f for ODEs of form y' = f(y)
fy_type = Callable[
    [
        np_1D_real_arr,
    ],
    np_1D_real_arr,
]

# Type of function f_t: R -> R^n, dependent on time only, returning vector in phase space
ft_type = Callable[
    [real_t],
    np_1D_real_arr,
]

jacobian = Callable[[real_t, np_1D_real_arr], np_2D_real_arr]
