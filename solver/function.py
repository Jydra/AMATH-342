"""Defines an interface for the function accessed by solver"""

from inspect import signature
from abc import ABC, abstractmethod
from typing import get_type_hints, Callable
import numpy as np

from lib.solver.types import (
    real_t,
    scalar_t,
    np_1D_real_arr,
    np_2D_real_arr,
    f_type,
    fy_type,
    ft_type,
    jacobian,
    SCALAR_TYPES,
)


class SolverFunction(ABC):
    f: Callable
    vf: Callable

    @classmethod
    @abstractmethod
    def _target_func_example(cls) -> Callable: ...

    @classmethod
    @abstractmethod
    def _fallback_func_example(cls) -> Callable: ...

    @property
    @abstractmethod
    def shape_in(self) -> tuple[int, ...]: ...

    @property
    @abstractmethod
    def shape_out(self) -> tuple[int, ...]: ...

    @abstractmethod  # init must be defined in child classes
    def __init__(
        self,
        dim: int,
        f: Callable,
    ):
        self._validate_signature(f)
        self.dim = dim
        self.f = f
        self.f_prime: Jacobian | None = None

    @classmethod
    def _validate_signature(cls, f: Callable) -> None:
        """
        Checks signature of self.f or type hint.
            - if f is a def function, checks both names and types
            - if f is a lambda, checks parameter names only
        """
        if not callable(f):
            return False

        try:
            sig = signature(f)
        except (ValueError, TypeError):
            raise ValueError(f"Could not retrieve the function signature of f")

        sig_target = signature(cls._target_func_example())
        sig_fallback = signature(cls._fallback_func_example())

        # Checks parameter types
        param_types = sig.parameters
        target_params = sig_target.parameters
        fallback_params = sig_fallback.parameters

        if not param_types:
            param_types = get_type_hints(f)

        if param_types != target_params and param_types != fallback_params:
            raise ValueError(
                f"f has parameters {param_types}; expected {target_params}"
            )

        # Checks return type
        return_type = sig.return_annotation
        target_return = sig_target.return_annotation
        fallback_return = sig_fallback.return_annotation

        if return_type != target_return and return_type != fallback_return:
            raise ValueError(
                f"f has return type {sig.return_annotation}; expected {target_return}"
            )

    @abstractmethod
    def eval(self, *args, **kwargs) -> np_1D_real_arr:
        """
        Evaluates function given arguments.

        Let:
            - d be the dimension of the solution, y(T), at some time T

        Returns:
            ndarray[d]
        """
        pass

    @abstractmethod
    def __call__(self, *args, **kwargs) -> np_2D_real_arr:
        """
        Evaluates function for each set of args
        Requires:
            - All args are of equal length

        Let:
            - n be the number of values for which f is to be calculated
            - d be the dimension of the solution, y(T), at some time T

        Returns:
            ndarray[n, d]: The values of f
        """
        pass


class ODEFunction(SolverFunction):
    @classmethod
    def _target_func_example(cls) -> Callable:
        def target(t: real_t, y: np_1D_real_arr) -> np_1D_real_arr: ...

        return target

    @classmethod
    def _fallback_func_example(cls) -> Callable:
        def fallback(t, y): ...

        return fallback

    @property
    def shape_in(self) -> tuple[int, ...]:
        return (self.dim,)

    @property
    def shape_out(self) -> tuple[int, ...]:
        return (self.dim,)

    def __init__(self, dim: int, f: f_type):
        super().__init__(dim, f)

        test_y = np.zeros(dim, dtype=real_t)
        test_img = f(real_t(0), test_y)
        if test_img.shape != self.shape_out:
            raise ValueError("The image of f has an incorrect shape")

        self.f_prime = None

        self.vf = lambda t, y: np.array([self.f(t_i, y[i]) for i, t_i in enumerate(t)])

    def set_deriv(self, f_prime: Jacobian):
        self.f_prime = f_prime

    def eval(self, t: real_t, y: np_1D_real_arr) -> np_1D_real_arr:
        """
        Evaluates function at a given t, y

        Let:
            - d be the dimension of the solution, y(T), at some time T
        Parameters:
            t (real_t): The value of time, for which f(t, y(t)) is to be calculated
            y (ndarray[d]): The value of the solution, for which f(t, y(t)) is to be calculated

        Returns:
            ndarray[d]: The value of f(t, y(t))
        """
        return self.f(t, y)

    def __call__(
        self, t_slice: np_1D_real_arr, y_slice: np_2D_real_arr
    ) -> np_2D_real_arr:
        """
        Evaluates function at a slice of t, y
        Requires:
            - len(t_slice) == len(y_slice)

        Let:
            - n be the number of values for which f(t, y(t)) is to be calculated
            - d be the dimension of the solution, y(T), at some time T
        Parameters:
            t_slice (ndarray[n]): The values of time, for each of which f(t, y(t)) is to be calculated
            y_slice (ndarray[n, d]): The values of the solution, for each of which f(t, y(t)) is to be calculated

        Returns:
            ndarray[n, d]: The values of f(t, y(t))
        """
        return self.vf(t_slice, y_slice)


class ODEVarFunction(SolverFunction):
    @classmethod
    def _target_func_example(cls) -> Callable:
        def target(w: np_1D_real_arr) -> np_1D_real_arr: ...

        return target

    @classmethod
    def _fallback_func_example(cls) -> Callable:
        def fallback(w): ...

        return fallback

    @property
    def shape_in(self) -> tuple[int, ...]:
        return (self.dim,)

    @property
    def shape_out(self) -> tuple[int, ...]:
        return (self.dim,)

    def __init__(self, dim: int, f: fy_type):
        super().__init__(dim, f)

        test_y = np.zeros(dim, dtype=real_t)
        test_img = f(test_y)
        if test_img.shape != self.shape_out:
            raise ValueError("The image of f has an incorrect shape")

        self.f_prime = None

        self.vf = lambda y: np.array([self.f(y_i) for i, y_i in enumerate(y)])

    def set_deriv(self, f_prime: Jacobian):
        self.f_prime = f_prime

    def eval(self, y: np_1D_real_arr) -> np_1D_real_arr:
        """
        Evaluates function at a given t, y

        Let:
            - d be the dimension of the solution, y(T), at some time T
        Parameters:
            t (real_t): The value of time, for which f(t, y(t)) is to be calculated
            y (ndarray[d]): The value of the solution, for which f(t, y(t)) is to be calculated

        Returns:
            ndarray[d]: The value of f(t, y(t))
        """
        return self.f(y)

    def __call__(self, y_slice: np_2D_real_arr) -> np_2D_real_arr:
        """
        Evaluates function at a slice of t, y
        Requires:
            - len(t_slice) == len(y_slice)

        Let:
            - n be the number of values for which f(t, y(t)) is to be calculated
            - d be the dimension of the solution, y(T), at some time T
        Parameters:
            t_slice (ndarray[n]): The values of time, for each of which f(t, y(t)) is to be calculated
            y_slice (ndarray[n, d]): The values of the solution, for each of which f(t, y(t)) is to be calculated

        Returns:
            ndarray[n, d]: The values of f(t, y(t))
        """
        return self.vf(y_slice)


class ODETimeFunction(SolverFunction):
    @classmethod
    def _target_func_example(cls) -> Callable:
        def target(t: real_t) -> np_1D_real_arr: ...

        return target

    @classmethod
    def _fallback_func_example(cls) -> Callable:
        def fallback(t): ...

        return fallback

    @property
    def shape_in(self) -> tuple[int, ...]:
        return (1,)

    @property
    def shape_out(self) -> tuple[int, ...]:
        return (self.dim,)

    def __init__(self, dim: int, f: ft_type):
        super().__init__(dim, f)

        test_t = real_t(0)
        test_img = f(test_t)

        if test_img.shape != self.shape_out:
            raise ValueError("The image of f has an incorrect shape")

        self.dim = test_img.shape[0]

        # Handle vectorized method with a flag?
        self.vft = lambda t: (
            lambda a: (
                np.array([self.f(t_i) for t_i in a]) if np.ndim(t) > 0 else self.f(t)
            )
        )(t)

    def eval(self, t: real_t) -> np_1D_real_arr:
        """
        Evaluates function at a given t

        Let:
            - d be the dimension of the solution, y(T), at some time T
        Parameters:
            t (real_t): The value of time, for which f_t(t) is to be calculated

        Returns:
            ndarray[d]: The value of f_t(t)
        """
        return self.f(t)

    def __call__(self, t_slice: np_1D_real_arr) -> np_2D_real_arr:
        """
        Evaluates function at a slice of t

        Let:
            - n be the number of values for which f_t(t) is to be calculated
            - d be the dimension of the solution, y(T)
        Parameters:
            t_slice (ndarray[n]): The values of time, for each of which f_t(t) is to be calculated

        Returns:
            ndarray[n, d]: The values of f_t(t)
        """
        return self.vft(t_slice)


class ODELinearFunction(ODEFunction):
    A: np_2D_real_arr
    f_t: ODETimeFunction

    def __init__(
        self,
        dim: int,
        A: np_2D_real_arr | scalar_t,
        f_t: ODETimeFunction | Callable | None = None,
    ):
        if isinstance(A, SCALAR_TYPES):
            A = np.array([[A]], dtype=real_t)

        if A.shape != (dim, dim):
            raise ValueError("A matrix has an incorrect shape")

        dim = A.shape[0]

        if f_t is None:
            f = lambda t, y: A @ y
        else:
            f = lambda t, y: A @ y + f_t(t)

        super().__init__(dim, f)
        self.A = A

        if f_t is None:
            self.f_t = ODETimeFunction(self.dim, lambda t: np.zeros(dim, dtype=real_t))
        elif isinstance(f_t, ODETimeFunction):
            self.f_t = f_t
        else:
            self.f_t = ODETimeFunction(dim, f_t)

    # TODO Add __call__() - there are nontrivial vectorization gains here


class Jacobian(SolverFunction):
    @classmethod
    def _target_func_example(cls) -> Callable:
        def target(t: real_t, w: np_1D_real_arr) -> np_2D_real_arr: ...

        return target

    @classmethod
    def _fallback_func_example(cls) -> Callable:
        def fallback(t, w): ...

        return fallback

    @property
    def shape_in(self) -> tuple[int,]:
        return (self.dim,)

    @property
    def shape_out(self) -> tuple[int, ...]:
        return (self.dim, self.dim)

    def __init__(self, dim: int, f: jacobian):
        super().__init__(dim, f)
        self.dim = dim

        test_y = np.zeros(dim, dtype=real_t)
        test_img = f(real_t(0), test_y)

        if test_img.shape != self.shape_out:
            raise ValueError(
                f"The image of f has an incorrect shape Expected:{self.shape_out}, Got:{test_img.shape}"
            )

        self.f_prime = None

        self.vf = lambda t, y: np.array(
            [self.f(t_i, y[t_i]) for i, t_i in enumerate(t)]
        )

    def set_deriv(self, f_prime: Jacobian):
        raise NotImplementedError

    def eval(self, t: real_t, y: np_1D_real_arr) -> np_1D_real_arr:
        """
        Evaluates function at a given t, y

        Let:
            - d be the dimension of the solution, y(T), at some time T
        Parameters:
            t (real_t): The value of time, for which f(t, y(t)) is to be calculated
            y (ndarray[d]): The value of the solution, for which f(t, y(t)) is to be calculated

        Returns:
            ndarray[d]: The value of f(t, y(t))
        """
        return self.f(t, y)

    def __call__(
        self, t_slice: np_1D_real_arr, y_slice: np_2D_real_arr
    ) -> np_2D_real_arr:
        """
        Evaluates function at a slice of t, y
        Requires:
            - len(t_slice) == len(y_slice)

        Let:
            - n be the number of values for which f(t, y(t)) is to be calculated
            - d be the dimension of the solution, y(T), at some time T
        Parameters:
            t_slice (ndarray[n]): The values of time, for each of which f(t, y(t)) is to be calculated
            y_slice (ndarray[n, d]): The values of the solution, for each of which f(t, y(t)) is to be calculated

        Returns:
            ndarray[n, d]: The values of f(t, y(t))
        """
        return self.vf(t_slice, y_slice)
