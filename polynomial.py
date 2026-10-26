import numpy as np
import numbers
from typing import Self
from typing import Callable

from lib.ode_types import real_t, scalar_t

import math


class Polynomial:
    """
    A class representing a polynomial.
    Coefficients arranged in ascending power
    """

    coeffs: np.ndarray  # least power to greatest
    eval_method: Callable

    def __init__(self, coeffs, order: int | None = None, eval_method=None):
        size = len(coeffs)
        assert size > 0
        if order is None:
            order = size - 1
        else:
            assert order >= 0

        # coeffs
        num_terms = order + 1
        num_cpy = min(num_terms, size)
        self.coeffs = np.zeros(num_terms, dtype=real_t)
        self.coeffs[:num_cpy] = coeffs[:num_cpy]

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
        assert isinstance(p, "Polynomial")
        cls.coeffs = p.coeffs.copy()
        cls.eval_method = p.eval_method
        return cls

    def __getitem__(self, n: int):
        if n < len(self.coeffs):
            return self.coeffs[n]
        else:
            return real_t(0.0)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, type(self)):
            return False
        # No short circuiting for first mismatch on large arrays
        if not np.array_equal(self.coeffs, other.coeffs):
            return False
        return True

    def __add__(self, other: "Polynomial | scalar_t"):
        if isinstance(other, scalar_t):
            array = self.coeffs.copy()
            array[0] += real_t(other)
            return Polynomial(array)

        if isinstance(other, Polynomial):
            size = max(self.order, other.order) + 1
            array = np.zeros(size, dtype=real_t)

            array[: self.order + 1] += self.coeffs[:]
            array[: other.order + 1] += other.coeffs[:]
            return Polynomial(array)

        return NotImplemented

    def __radd__(self, other):
        return self.__add__(other)

    def __iadd__(self, other):
        if isinstance(other, numbers.Number):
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
        if isinstance(other, numbers.Number):
            array = self.coeffs * other  # creates copy
            return Polynomial(array)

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
        if isinstance(other, numbers.Number):
            self.coeffs *= other
            return self

        if isinstance(other, Polynomial):
            order = self.order + other.order
            array = np.zeros(order + 1)
            for i, c_i in enumerate(self.coeffs):
                for j, c_j in enumerate(other.coeffs):
                    array[i + j] += c_i * c_j
            self.coeffs = array
            return self
        return NotImplemented

    def __truediv__(self, other):
        if isinstance(other, numbers.Number):
            if other == 0:
                return ZeroDivisionError
            array = self.coeffs / other
            return Polynomial(array)
        return NotImplemented

    def __rtruediv__(self, other):
        if isinstance(other, numbers.Number):
            if other == 0:
                return ZeroDivisionError
            self.coeffs /= other
            return self
        return NotImplemented

    def __neg__(self):
        array = self.coeffs * (-1)
        return Polynomial(array)

    def __sub__(self, other):
        return self + (-other)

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
        if isinstance(x, (numbers.Number, np.generic)):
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

    def deriv(self) -> Self:
        """
        Returns the derivative of the Polynomial
        """
        array = np.zeros(self.order)
        array[:] = self.coeffs[1 : self.order + 1] * np.arange(1, self.order + 1)
        return type(self)(array)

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
        assert size > 1
        assert len(y) == size
        assert len(np.unique(t)) == size
        self.t = t
        self.y = y

        denoms = t - t[np.newaxis, :].T
        denoms += np.diag(np.ones(size, dtype=real_t))
        denoms = 1 / np.prod(denoms, 0)
        self.w = denoms

    def to_polynomial(self) -> Polynomial:
        size = len(self.t)
        p = Polynomial([0], size)
        for i, _v in enumerate(self.t):
            p += Polynomial.from_roots(np.delete(self.t, i)) * self.w[i] * self.y[i]
        return p

    @staticmethod
    def mth_basis_poly(t: np.ndarray, y: np.ndarray, m: int):
        size = len(t)
        assert size > 1
        assert len(y) == size
        assert len(np.unique(t)) == size
        assert m >= 0
        assert m < size

        t_m = np.delete(t, m)
        return Polynomial.from_roots(t_m) / np.prod(t[m] - t_m)

    def __call__(self, x):
        """
        Evaluates LagrangeInterpolatingPolynomial at x
        x : scalar or vector
        returns scalar or vector depending on x
        """
        scalar = False
        if isinstance(x, (numbers.Number, np.generic)):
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
    def from_rodrigues(cls, n: int):
        math.factorial
        pass


if __name__ == "__main__":
    from matplotlib import pyplot as plt

    # Tests
    print("OBJECT CREATION")
    p1_coeffs = np.array([0, 1])
    p = Polynomial(p1_coeffs)  # p(x) = x
    print(f"From coefficients {p1_coeffs},")
    print("p1(x) is", p)
    print()
    print("From (p1 + 1) * (p1 - 1) * (p1 + 2),")
    p2 = (p + 1) * (p - 1) * (p + 2)  # p2(x) = (x + 1)(x - 1)(x + 2)
    print("p2(x) is", p2)
    print()
    p3_roots = np.array([-1, 1, -2], dtype=real_t)
    p3 = Polynomial.from_roots(p3_roots)
    print(f"From roots {p3_roots},")
    print("p3(x) is", p3)
    print("\n")

    # Equality
    print("EQUALITY")
    print("p2(x) is equal to p3(x):", p2 == p3)
    print("\n")

    # Evaluation
    print("EVALUATION")
    print("p2(2) is:", p2(-2.0000001))
    p2_pts = np.array([-2, -1, 0, 1, 2])
    print(f"p2({p2_pts}) is:", p2(p2_pts))  # multiple points
    p2_test_val = -2.0000001
    print(
        f"p2({p2_test_val}) by standard evaluation:",
        Polynomial.eval_standard(p2.coeffs, -2.0000001),
    )
    print(
        f"p2({p2_test_val}) by Horner evaluation:",
        Polynomial.eval_horner(p2.coeffs, -2.0000001),
    )
    print(  # array test eval_standard
        f"p2({p2_pts})",
        Polynomial.eval_standard(p2.coeffs, p2_pts),
    )
    print(  # array test eval_horner
        f"p2({p2_pts}):", Polynomial.eval_horner(p2.coeffs, p2_pts)
    )
    roots_destructive_cancellation = np.ones(30, dtype=real_t) * 2
    p4 = Polynomial.from_roots(roots_destructive_cancellation)
    print("p4(x) is:", p4)
    p4_test_val = 2.001
    print(
        f"Standard evaluation p4({p4_test_val})",
        Polynomial.eval_standard(p4.coeffs, p4_test_val),
    )
    print(
        f"Horner evaluation p4({p4_test_val})",
        Polynomial.eval_horner(p4.coeffs, p4_test_val),
    )
    print("\n")

    print("CALCULUS OPERATIONS")
    print("p2(x) is:", p2)
    print("The antiderivative of p2(x) is:", p2.antideriv())
    print("The indefinite integral of p2(x) from 1 to 6 is:", p2.int_indefinite(1, 6))
    print("The indefinite integral of p2(x) from 6 to 1 is:", p2.int_indefinite(6, 1))
    print("The derivative of the antiderivative of p2(x) is:", p2.antideriv().deriv())
    print("The antiderivative of the derivative of p2(x) is:", p2.deriv().antideriv())
    print("\n")

    # Lagrange Interpolating Polynomials
    print("LAGRANGE INTERPOLATING POLYNOMIALS")
    t = np.array([0, 1, 2, 3], dtype=np.float64)
    y = np.array([1, 1, 1, 1], dtype=np.float64)
    lp = LagrangeInterpolatingPolynomial(t, y)
    lpp = lp.to_polynomial()
    print(f"t:{t}")
    print(f"y:{y}")
    print("LagrangeInterpolatingPolynomial converted to standard form:\n", lpp)
    print("\n")

    t = np.array([0.0, 0.1, 0.4, 0.8, 1.5, 2.2, 2.6, 2.9, 3.0], dtype=np.float64)
    y = np.array([0.0, 3, 0.0, -1, 2, 4, 4, 4, 1], dtype=np.float64)
    lp = LagrangeInterpolatingPolynomial(t, y)
    lpp = lp.to_polynomial()
    print(f"t:{t}")
    print(f"y:{y}")
    print("LagrangeInterpolatingPolynomial converted to standard form:\n", lpp)
    print("\n")

    print("EVALUATING LAGRANGE POLYNOMIALS ON DIFFERENT DOMAINS")
    domain = np.array([2])
    print("Domain R^(1x1)):\t lp =", lp(domain), "\t\t\t\t, lpp=", lpp(domain))
    domain = 3
    print("Domain R^1):\t\t lp =", lp(domain), "\t\t\t\t\t, lpp=", lpp(domain))
    domain = np.array([0, 1, 1.5])
    print("Domain is R^(nx1)):\t lp =", lp(domain), "\t, lpp=", lpp(domain))
    print("\n")

    # Plotting
    print("PLOT TEST")
    # Plot of LP fitted to data
    t_min = min(t)
    t_max = max(t)
    t_plot = np.linspace(t_min, t_max, 200)

    plt.plot(t_plot, lp(t_plot))
    for i, val in enumerate(t):
        plt.plot(val, y[i], "rx")
    plt.grid(visible=True, axis="both")
    plt.xticks(t)
    plt.yticks([0])
    plt.show()

    # Plot of LP basis polynomials
    t_a = np.array([0, 1, 2, 3, 4, 5, 6, 7], dtype=real_t)
    y_a = np.ones(t_a.size, dtype=real_t)
    p_a = [
        y_a[i] * LagrangeInterpolatingPolynomial.mth_basis_poly(t_a, y_a, i)
        for i in range(t_a.size)
    ]
    t_a_plot = np.linspace(min(t_a), max(t_a), 200)
    for p in p_a:
        plt.plot(t_a_plot, p(t_a_plot))
    plt.grid(visible=True, axis="both")
    plt.xticks(t_a)
    plt.yticks([0, 1])
    plt.show()
