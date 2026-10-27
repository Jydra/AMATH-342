import numpy as np
from typing import Callable
from dataclasses import dataclass

from lib.constants import TOL
from lib.ode_types import real_t, int_arg_t, scalar_t, np_1D_real_arr, SCALAR_TYPES

import math


def eval_horner(
    coeffs: np_1D_real_arr, x: scalar_t | np_1D_real_arr
) -> scalar_t | np_1D_real_arr:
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


@dataclass(frozen=True)
class Polynomial:
    """
    A class representing a polynomial.
    Coefficients arranged in ascending power
    """

    coeffs: np.ndarray  # least power to greatest
    eval_method: Callable = eval_horner

    def __init__(
        self, coeffs: list[scalar_t] | np.ndarray, eval_method: Callable | None = None
    ):
        if isinstance(coeffs, list):
            coeffs = np.array(coeffs, dtype=real_t)
        else:
            coeffs = coeffs.copy()

        coeffs[np.abs(coeffs) < TOL] = real_t(0)  # Elements below TOL are treated as 0

        if len(coeffs) > 1:
            coeffs = np.trim_zeros(coeffs, trim="b")  # remove trailing zeros

        size = len(coeffs)
        if size == 0:
            coeffs = np.array([0], dtype=real_t)

        # eval_method
        if eval_method is None:
            eval_method = eval_horner
        else:
            eval_method = eval_method

        object.__setattr__(self, "coeffs", coeffs)
        object.__setattr__(self, "eval_method", eval_method)

    @classmethod
    def from_roots(cls, roots: list | np.ndarray) -> "Polynomial":
        """
        Given an array representing coefficients in the factored form of a polynomial,
        returns the array of polynomial coefficients in standard form (least power to greatest)
        """
        if isinstance(roots, list):
            roots = np.array(roots, dtype=real_t)
        temp = Polynomial([real_t(1)])
        temp = temp.add_roots(roots)
        return cls(temp.coeffs, eval_horner)

    @classmethod
    def from_poly(cls, p: "Polynomial") -> "Polynomial":
        """
        Instantiates a Polynomial by deepcopy of another Polynomial
        """
        if not isinstance(p, Polynomial):
            raise ValueError("p is not a Polynomial")
        return cls(p.coeffs.copy(), p.eval_method)

    def __getitem__(self, n: int):
        if n < len(self.coeffs):
            return self.coeffs[n]
        else:
            return real_t(0.0)  # Higher order term than defined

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

    def __add__(self, other: "Polynomial | scalar_t") -> "Polynomial":
        if isinstance(other, SCALAR_TYPES):
            array = self.coeffs.copy()
            array[0] += real_t(other)
            return Polynomial(array, self.eval_method)

        if isinstance(other, Polynomial):
            size = max(self.order, other.order) + 1
            array = np.zeros(size, dtype=real_t)

            array[: self.order + 1] += self.coeffs[:]
            array[: other.order + 1] += other.coeffs[:]
            return Polynomial(array, self.eval_method)

        return NotImplemented

    def __radd__(self, other) -> "Polynomial":
        return self.__add__(other)

    # def __iadd__(self, other) -> "Polynomial":
    #     if isinstance(other, SCALAR_TYPES):
    #         self.coeffs[0] += other
    #         return self

    #     if isinstance(other, Polynomial):
    #         size = max(self.order, other.order) + 1
    #         array = np.zeros(size, dtype=real_t)
    #         array[: self.order + 1] += self.coeffs[:]
    #         array[: other.order + 1] += other.coeffs[:]
    #         self.coeffs = array
    #         return self
    #     return NotImplemented

    def __mul__(self, other) -> "Polynomial":
        if isinstance(other, SCALAR_TYPES):
            array = self.coeffs * other  # creates copy
            return Polynomial(array, self.eval_method)

        if isinstance(other, Polynomial):
            order = self.order + other.order
            array = np.zeros(order + 1, dtype=real_t)
            for i, c_i in enumerate(self.coeffs):
                for j, c_j in enumerate(other.coeffs):
                    array[i + j] += c_i * c_j
            return Polynomial(array, self.eval_method)
        return NotImplemented

    def __rmul__(self, other) -> "Polynomial":
        return self.__mul__(other)

    # def __imul__(self, other):
    #     if isinstance(other, SCALAR_TYPES):
    #         self.coeffs *= other
    #         return self

    #     if isinstance(other, Polynomial):
    #         order = self.order + other.order
    #         array = np.zeros(order + 1, dtype=real_t)
    #         for i, c_i in enumerate(self.coeffs):
    #             for j, c_j in enumerate(other.coeffs):
    #                 array[i + j] += c_i * c_j
    #         self.coeffs = array
    #         return self
    #     return NotImplemented

    def __truediv__(self, other) -> "Polynomial":
        if isinstance(other, SCALAR_TYPES):
            if other == 0:
                raise ZeroDivisionError("The denominator must not be zero")
            array = self.coeffs / other
            return Polynomial(array, self.eval_method)
        return NotImplemented

    def __neg__(self) -> "Polynomial":
        array = self.coeffs * (-1)
        return Polynomial(array, self.eval_method)

    def __sub__(self, other) -> "Polynomial":
        return self + (-other)

    def __pow__(self, exponent: int_arg_t) -> "Polynomial":
        # get bits of exponent
        if exponent < 0:
            raise ValueError("Polynomial should not be raised to a negative exponent")

        poly = Polynomial([1])
        curr_pow = Polynomial.from_poly(self)  # deep copy

        if exponent == 0:
            return Polynomial([1])

        if exponent == 1:
            return curr_pow

        exp_bits = [int(x) for x in bin(exponent)[:1:-1]]
        for i in exp_bits:
            if i == 1:
                poly *= curr_pow
            curr_pow = curr_pow * curr_pow

        return poly

    def __call__(self, x: scalar_t | np_1D_real_arr) -> scalar_t | np_1D_real_arr:
        return self.eval_method(self.coeffs, x)

    def __repr__(self) -> str:
        return "Polynomial(" + str(self.coeffs) + ")"

    @staticmethod
    def eval_standard(
        coeffs: np_1D_real_arr, x: scalar_t | np_1D_real_arr
    ) -> scalar_t | np_1D_real_arr:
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

    def compose(self, p: "Polynomial") -> "Polynomial":
        if isinstance(p, Polynomial):
            p_new = Polynomial([0])
            for i, c in enumerate(self.coeffs):
                p_new += c * p**i
            return p_new

    def deriv(self, n: int_arg_t = 1) -> "Polynomial":
        """
        Returns the derivative of the Polynomial
        Returns new Polynomial
        """
        if n < 0:
            raise ValueError("Cannot derive Polynomial a negative number of times")

        if n == 0:
            return self

        if self.order == 0:
            return Polynomial(np.array([0], dtype=real_t), self.eval_method)

        coeffs = self.coeffs.copy()
        order = self.order
        for i in range(n):
            coeffs = coeffs[1 : order + 1] * np.arange(1, order + 1)
            order -= 1
        return Polynomial(coeffs, self.eval_method)

    def antideriv(self) -> "Polynomial":
        """
        Returns the antiderivative of the Polynomial
        """
        array = np.zeros(self.order + 2)
        array[1:] = self.coeffs[0 : self.order + 2] / np.arange(1, self.order + 2)
        return Polynomial(array, self.eval_method)

    def int_indefinite(
        self, a: scalar_t | np_1D_real_arr, b: scalar_t | np_1D_real_arr
    ) -> scalar_t | np_1D_real_arr:
        """
        Returns the indefinite integral of the Polynomial from a to b.
        Vectorized, and allows broadcasting
        """
        a_is_scalar = isinstance(a, scalar_t)
        b_is_scalar = isinstance(b, scalar_t)

        len_a = 1 if a_is_scalar else len(a)
        len_b = 1 if b_is_scalar else len(b)

        if len_a == 0 or len_b == 0:
            raise ValueError("Length of a and b must be greater than 1")

        if max(len_a, len_b) == 1:
            a = np.array([a], dtype=real_t)
            b = np.array([b], dtype=real_t)
        elif min(len_a, len_b) == 1 and max(len_a, len_b) != 1:
            size = max(len_a, len_b)
            a = a * np.ones(size, dtype=real_t)
            b = b * np.ones(size, dtype=real_t)
        elif len_a != len_b:
            raise ValueError(
                "Lengths of a and b are mismatched and cannot be broadcasted"
            )

        p = self.antideriv()
        res = p(b) - p(a)
        return res

    @property
    def order(self) -> int:
        return len(self.coeffs) - 1

    def add_roots(self, roots: list | np.ndarray) -> "Polynomial":
        if isinstance(roots, list):
            roots = np.array(roots, dtype=real_t)
        init_len = len(self.coeffs)
        num_roots = len(roots)
        if num_roots == 0:
            return self
        size = init_len + num_roots
        coeffs = np.zeros(size, dtype=real_t)
        coeffs[size - init_len :] = self.coeffs[:]
        for i, r_i in enumerate(roots):
            coeffs[size - i - init_len - 1 : size - 1] = (
                coeffs[size - i - init_len - 1 : size - 1]
                - coeffs[size - i - init_len : size] * r_i
            )
        return Polynomial(coeffs, self.eval_method)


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
        p = Polynomial([0])
        for i, _ in enumerate(self.t):
            c = self.w[i] * self.y[i]
            if c != 0:
                a = Polynomial.from_roots(np.delete(self.t, i)) * (
                    self.w[i] * self.y[i]
                )
                p += a
        return p

    @staticmethod
    def mth_basis_poly(t: np_1D_real_arr, y: np_1D_real_arr, m: int) -> Polynomial:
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

    def __call__(self, x: scalar_t | np_1D_real_arr) -> scalar_t | np_1D_real_arr:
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
                dtype=real_t,
            )
            / np.sum(
                np.true_divide(self.w, diffs, where=(diffs != 0), out=None),
                axis=1,
                dtype=real_t,
            ),
        )
        if scalar:
            result = result[0]

        return result


class LegendrePolynomial:
    # function to transform polynomial range from [-1, 1] to anything else
    @classmethod
    def from_rodrigues(cls, n: int_arg_t) -> Polynomial:
        """Coefifcients explode"""
        if n < 0:
            raise ValueError("Invalid index")

        comb_coeffs = [
            (-1) ** (n - i // 2) * math.comb(n, i // 2) if i % 2 == 0 else 0
            for i in range(2 * n + 1)
        ]
        norm_fact = 2 << (n - 1)
        coeffs = [
            c * math.comb(i + n, n) / norm_fact for i, c in enumerate(comb_coeffs[n:])
        ]

        f = lambda c, x: LegendrePolynomial.bonnet_eval(n, x)
        return Polynomial(coeffs, eval_method=f)

    @classmethod
    def bonnet_eval(
        cls, n: int_arg_t, x: scalar_t | np_1D_real_arr
    ) -> scalar_t | np_1D_real_arr:
        """
        Evaluates a Legendre polynomial using Bonnet's recursion formula.
        Can evaluate until n = 813
        """
        p2 = 1
        p1 = x

        for i in range(2, n + 1):
            a = (2 * i - 1) * p1 * x
            b = (i - 1) * p2
            p2 = p1
            p1 = (a - b) / i

        return p1

    # note on roots
    #   - All roots are in [-1, 1]
    #   - All roots are symmetric about t = 0, i.e. just find +ve
    #   - Odd polynomials have a root at t = 0
    #   - Even polynomials -> solve for +ve root of x^2

    # Root finding
    #   1. Start at t = 0
    #   2. Use successive newton iterations on deriv to find extrema
    #   3.
