import numpy as np
import numbers
from typing import Self
from typing import Callable

from lib.constants import TOL
from lib.ode_types import real_t, int_arg_t, scalar_t, SCALAR_TYPES

import math


class Polynomial:
    """
    A class representing a polynomial.
    Coefficients arranged in ascending power
    """

    coeffs: np.ndarray  # least power to greatest
    eval_method: Callable

    def __init__(self, coeffs: list[scalar_t] | np.ndarray, eval_method=None):
        if isinstance(coeffs, list):
            coeffs = np.array(coeffs, dtype=real_t)
        else:
            coeffs = coeffs.copy()

        coeffs[np.abs(coeffs) < TOL] = real_t(0)  # Elements below TOL are treated as 0
        coeffs = np.trim_zeros(coeffs, trim="b")  # remove trailing zeros

        size = len(coeffs)
        if size == 0:
            raise ValueError("No coefficients in Polynomial initialization")

        # coeffs
        self.coeffs = coeffs.copy()

        # eval_method
        if eval_method is None:
            self.eval_method = Polynomial.eval_horner
        elif eval_method not in [Polynomial.eval_standard, Polynomial.eval_horner]:
            return ValueError(f"Invalid eval method specified for Polynomial {self}")

    @classmethod
    def from_roots(cls, roots: np.ndarray):
        """
        Given an array representing coefficients in the factored form of a polynomial,
        returns the array of polynomial coefficients in standard form (least power to greatest)
        """
        temp = Polynomial([real_t(1)])
        temp.add_roots(roots)
        return cls(temp.coeffs)

    @classmethod
    def from_poly(cls, p: "Polynomial"):
        """
        Instantiates a Polynomial by deepcopy of another Polynomial
        """
        if isinstance(p, Polynomial):
            raise ValueError("p is not a Polynomial")
        return cls(p.coeffs.copy(), p.eval_method)

    def __getitem__(self, n: int):
        if n < len(self.coeffs):
            return self.coeffs[n]
        else:
            return real_t(0.0)

    # TODO: check order 0 poly equal to equiv scalar
    def __eq__(self, other: object) -> bool:
        """
        Polynomial.order and Polynomial.eval_method do not matter
        """
        # Order 0 polynomial is a constant
        if (
            self.order == 0
            and isinstance(other, SCALAR_TYPES)
            and np.abs(self.coeffs[0] - other) < TOL
        ):
            return True

        if not isinstance(other, type(self)):
            return False

        # No short circuiting for first mismatch on large arrays
        if not np.array_equal(self.coeffs, other.coeffs):
            return False

        return True

    def __add__(self, other: "Polynomial | scalar_t"):
        if isinstance(other, SCALAR_TYPES):
            array = self.coeffs.copy()
            array[0] += real_t(other)
            return Polynomial(array, self.eval_method)

        if isinstance(other, Polynomial):
            size = max(self.order, other.order) + 1
            array = np.zeros(size, dtype=real_t)

            array[: self.order + 1] += self.coeffs[:]
            array[: other.order + 1] += other.coeffs[:]
            return Polynomial(array, max(self.order, other.order))

        return NotImplemented

    def __radd__(self, other):
        return self.__add__(other)

    def __iadd__(self, other):
        if isinstance(other, SCALAR_TYPES):
            self.coeffs[0] += other
            return self

        if isinstance(other, Polynomial):
            size = max(self.order, other.order) + 1
            array = np.zeros(size, dtype=real_t)
            array[: self.order + 1] += self.coeffs[:]
            array[: other.order + 1] += other.coeffs[:]
            self.coeffs = array
            return self
        return NotImplemented

    def __mul__(self, other):
        if isinstance(other, SCALAR_TYPES):
            array = self.coeffs * other  # creates copy
            return Polynomial(array, self.eval_method)

        if isinstance(other, Polynomial):
            order = self.order + other.order
            array = np.zeros(order + 1, dtype=real_t)
            for i, c_i in enumerate(self.coeffs):
                for j, c_j in enumerate(other.coeffs):
                    array[i + j] += c_i * c_j
            return Polynomial(array)
        return NotImplemented

    def __rmul__(self, other):
        return self.__mul__(other)

    def __imul__(self, other):
        if isinstance(other, SCALAR_TYPES):
            self.coeffs *= other
            return self

        if isinstance(other, Polynomial):
            order = self.order + other.order
            array = np.zeros(order + 1, dtype=real_t)
            for i, c_i in enumerate(self.coeffs):
                for j, c_j in enumerate(other.coeffs):
                    array[i + j] += c_i * c_j
            self.coeffs = array
            return self
        return NotImplemented

    def __truediv__(self, other):
        if isinstance(other, SCALAR_TYPES):
            if other == 0:
                return ZeroDivisionError
            array = self.coeffs / other
            return Polynomial(array, self.eval_method)
        return NotImplemented

    def __neg__(self):
        array = self.coeffs * (-1)
        return Polynomial(array, self.eval_method)

    def __sub__(self, other):
        return self + (-other)

    def __pow__(self, exponent: int_arg_t):
        # get bits of exponent
        exp_bits = [int(x) for x in bin(exponent)[2:]]

        poly = Polynomial.from_poly(self)  # deep copy
        curr_pow = Polynomial(self.coeffs, self.eval_method)
        for i in exp_bits:
            if i == 1:
                poly *= curr_pow
            curr_pow = curr_pow * curr_pow

        return poly

    def __call__(self, x):
        return self.eval_method(self.coeffs, x)

    def __repr__(self) -> str:
        return "Polynomial(" + str(self.coeffs) + ")"

    @staticmethod
    def eval_standard(coeffs, x):
        """
        Evaluates the polynomial using a 1 x n Vandermonde matrix
        x : scalar or vector
        returns scalar or vector depending on x
        """
        scalar = False
        if isinstance(x, SCALAR_TYPES):
            x = np.array([x], dtype=real_t)
            scalar = True
        a = np.vander(x, len(coeffs), increasing=True)

        result = a @ coeffs
        if scalar:
            return result[0]
        return result

    @staticmethod
    def eval_horner(coeffs, x):
        """
        Evaluates the polynomial using Horner's method
        x : scalar or vector
        returns scalar or vector depending on x
        """
        scalar = True
        num_pts = 1
        val = None

        if isinstance(x, np.ndarray):
            num_pts = len(x)
            scalar = False
        val = np.zeros(num_pts, dtype=real_t)

        for a in coeffs[::-1]:
            val = a + x * val

        result = val
        if scalar:
            result = result[0]
        return result

    def deriv(self) -> "Polynomial":
        """
        Returns the derivative of the Polynomial
        """
        if self.order == 0:
            self.coeffs = np.array([0], dtype=real_t)

        array = np.zeros(self.order, dtype=real_t)
        array[:] = self.coeffs[1 : self.order + 1] * np.arange(1, self.order + 1)
        return Polynomial(array, self.eval_method)

    def antideriv(self) -> Self:
        """
        Returns the antiderivative of the Polynomial
        """
        array = np.zeros(self.order + 2)
        array[1:] = self.coeffs[0 : self.order + 2] / np.arange(1, self.order + 2)
        return type(self)(array)

    def int_indefinite(self, a, b):
        """
        Returns the indefinite integral of the Polynomial from a to b
        """
        p = self.antideriv()
        return p(b) - p(a)

    @property
    def order(self):
        return len(self.coeffs) - 1

    def add_roots(self, roots: np.ndarray):
        init_len = len(self.coeffs)
        num_roots = len(roots)
        size = init_len + num_roots
        assert size > 0
        coeffs = np.zeros(size, dtype=real_t)
        coeffs[size - init_len :] = self.coeffs[:]
        for i, r_i in enumerate(roots):
            coeffs[size - i - init_len - 1 : size - 1] = (
                coeffs[size - i - init_len - 1 : size - 1]
                - coeffs[size - i - init_len : size] * r_i
            )
        self.coeffs = coeffs


class LagrangeInterpolatingPolynomial:
    t: np.ndarray
    y: np.ndarray
    w: np.ndarray

    def __init__(self, t: np.ndarray, y: np.ndarray):
        """
        t: 1D dependent variable, must be sorted
        y: nD independent variable
        """
        size = len(t)
        if size < 2:
            raise ValueError("t must be an array of at least length 2")
        if len(y) != size:
            raise ValueError("t and y must be of equal length")
        if len(np.unique(t)) != size:
            raise ValueError("The points of t must be unique")
        self.t = t
        self.y = y

        denoms = t - t[np.newaxis, :].T
        denoms += np.diag(np.ones(size, dtype=real_t))
        denoms = 1 / np.prod(denoms, 0)
        self.w = denoms

    def to_polynomial(self) -> Polynomial:
        size = len(self.t)
        p = Polynomial([0], size)
        for i in range(self.t):
            p += Polynomial.from_roots(np.delete(self.t, i)) * self.w[i] * self.y[i]
        return p

    @staticmethod
    def mth_basis_poly(t: np.ndarray, y: np.ndarray, m: int):
        size = len(t)
        if size < 2:
            raise ValueError("t must be an array of at least length 2")
        if len(y) != size:
            raise ValueError("t and y must be of equal length")
        if len(np.unique(t)) != size:
            raise ValueError("The points of t must be unique")
        if m < 0:
            raise ValueError("m must be greater than 0")
        if m >= size:
            raise ValueError(f"m must be an index from {0} to {size}")

        t_m = np.delete(t, m)
        return Polynomial.from_roots(t_m) / np.prod(t[m] - t_m)

    def __call__(self, x):
        """
        Evaluates LagrangeInterpolatingPolynomial at x
        x : scalar or vector
        returns scalar or vector depending on x
        """
        scalar = False
        if isinstance(x, SCALAR_TYPES):
            x = np.array([x], dtype=real_t)
            scalar = True
        diffs = x[np.newaxis, :].T - self.t
        i_s = np.argmin(np.abs(diffs), axis=1)
        d_s = np.abs(diffs[np.arange(diffs.shape[0]), i_s])

        result = np.where(
            d_s < 1e-15,
            self.y[i_s],
            np.sum(
                np.true_divide(self.w * self.y, diffs, where=(diffs != 0), out=None),
                axis=1,
            )
            / np.sum(
                np.true_divide(self.w, diffs, where=(diffs != 0), out=None),
                axis=1,
            ),
        )
        if scalar:
            result = result[0]

        return result


class LegendrePolynomial:
    # function to transform polynomial range from [-1, 1] to anything else
    @classmethod
    def from_rodrigues(cls, n: int_arg_t):
        p = Polynomial([-1, 0, 1]) ** n
        for i in range(n):
            p = p.deriv()
        return real_t(1) / ((2**n) * math.factorial(n))
