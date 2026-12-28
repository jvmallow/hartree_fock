# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo>=0.14",
#     "matplotlib>=3.7",
#     "numpy>=1.24",
#     "scipy>=1.10",
# ]
# ///
"""Numerical Hartree-Fock (HF) method for atoms.

This file is a Marimo notebook and an importable Python module. It implements
the method in:

    P. S. Bagus and J. V. Mallow, "Atomic structure calculations without
    quantum mechanics: A project-based undergraduate physics course",
    Lat. Am. J. Phys. Educ. 20(1), 1303 (2026).
    http://www.lajpe.org/mar26/20_1_03.pdf

Notebook:  hartree_fock notebook --edit
App:       hartree_fock notebook
Module:    from hartree_fock import solve_hf
           result = solve_hf(6, "1s2 2s2 2p2", "3P")
           print(result.energy)          # -37.68862 hartree

All quantities are in atomic units (hbar = m = e = 1) unless a name says
otherwise.
"""

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="Hartree-Fock theory for atoms")

with app.setup:
    import math
    import re
    from dataclasses import dataclass, field

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    from scipy.linalg import eigh_tridiagonal, solve_banded

    HARTREE_EV = 27.2114  # Reference 12 of the paper
    ALPHA = 1 / 137.035999  # fine-structure constant = 1/c in atomic units
    ELEMENTS = "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar".split()
    L_LETTERS = "spdf"

    # Terms of one open p^N shell. Each value is the coefficient of F2(p,p),
    # relative to the average of the configuration.
    P_TERMS = {
        2: {"3P": -3 / 25, "1D": 3 / 25, "1S": 12 / 25},
        3: {"4S": -9 / 25, "2D": 0.0, "2P": 6 / 25},
        4: {"3P": -3 / 25, "1D": 3 / 25, "1S": 12 / 25},
    }
    # Seniority of each p^N term. The two-configuration method uses it.
    P_SENIORITY = {
        0: {"1S": 0},
        1: {"2P": 1},
        2: {"3P": 2, "1D": 2, "1S": 0},
        3: {"4S": 3, "2D": 3, "2P": 1},
        4: {"3P": 2, "1D": 2, "1S": 0},
    }
    # Terms of two open s shells: coefficient of G0, relative to the average.
    # The 1S term is not included: its HF solution is not a reliable upper bound.
    SS_TERMS = {"3S": -0.5}

    # Neutral ground configurations and terms, H to Ar.
    GROUND = [
        ("1s1", "2S"), ("1s2", "1S"),
        ("1s2 2s1", "2S"), ("1s2 2s2", "1S"),
        ("1s2 2s2 2p1", "2P"), ("1s2 2s2 2p2", "3P"), ("1s2 2s2 2p3", "4S"),
        ("1s2 2s2 2p4", "3P"), ("1s2 2s2 2p5", "2P"), ("1s2 2s2 2p6", "1S"),
        ("1s2 2s2 2p6 3s1", "2S"), ("1s2 2s2 2p6 3s2", "1S"),
        ("1s2 2s2 2p6 3s2 3p1", "2P"), ("1s2 2s2 2p6 3s2 3p2", "3P"),
        ("1s2 2s2 2p6 3s2 3p3", "4S"), ("1s2 2s2 2p6 3s2 3p4", "3P"),
        ("1s2 2s2 2p6 3s2 3p5", "2P"), ("1s2 2s2 2p6 3s2 3p6", "1S"),
    ]


@app.class_definition
@dataclass(frozen=True)
class Shell:
    """One nl shell and its number of electrons."""

    n: int
    l: int
    q: float

    @property
    def label(self):
        return f"{self.n}{L_LETTERS[self.l]}"

    @property
    def capacity(self):
        return 4 * self.l + 2


@app.class_definition
@dataclass
class Functional:
    """Total energy as a sum of radial integrals.

    E = sum_i q_i I_i + sum F[i, j, k] F^k(i, j) + sum G[i, j, k] G^k(i, j)

    The keys have i <= j for F and i < j for G.
    """

    q: list
    F: dict = field(default_factory=dict)
    G: dict = field(default_factory=dict)


@app.class_definition
class HFError(RuntimeError):
    """The Hartree-Fock iterations gave no valid solution."""


@app.class_definition
@dataclass
class HFResult:
    """Solution of one Hartree-Fock or two-configuration calculation."""

    Z: int
    shells: list
    term: str
    energy: float
    kinetic: float
    eps: np.ndarray  # orbital energies
    P: np.ndarray  # radial functions P(r) = r R(r), one row for each shell
    P_start: np.ndarray  # radial functions before the first iteration
    r: np.ndarray
    r_mean: np.ndarray  # expectation values <r>
    occupations: np.ndarray
    weights: np.ndarray  # c_i of the configurations
    history: list  # (total energy, largest orbital change) by iteration
    converged: bool

    @property
    def labels(self):
        return [s.label for s in self.shells]

    @property
    def sigma(self):
        """Screening constants from sigma = Z - <r>_H / <r>.

        <r>_H = [3 n^2 - l(l+1)] / 2 is the value for hydrogen.
        """
        r_h = np.array([(3 * s.n**2 - s.l * (s.l + 1)) / 2 for s in self.shells])
        return self.Z - r_h / self.r_mean

    @property
    def virial(self):
        """-V/T. An exact HF solution gives 2."""
        return -(self.energy - self.kinetic) / self.kinetic

    def index(self, label):
        return self.labels.index(label)


@app.function
def parse_configuration(text):
    """Change "1s2 2s2 2p2" into a list of Shell objects."""
    shells = []
    for token in text.split():
        m = re.fullmatch(r"([1-9])([spdf])(\d{1,2})", token)
        if not m:
            raise ValueError(f"'{token}' is not a shell. Use a form such as 2p3.")
        n, l, q = int(m[1]), L_LETTERS.index(m[2]), int(m[3])
        if l >= n:
            raise ValueError(f"{token}: l must be less than n.")
        if not 1 <= q <= 4 * l + 2:
            raise ValueError(f"{token}: this shell holds 1 to {4 * l + 2} electrons.")
        shells.append(Shell(n, l, q))
    if not shells:
        raise ValueError("The configuration is empty.")
    labels = [s.label for s in shells]
    if len(set(labels)) != len(labels):
        raise ValueError("A shell occurs more than one time.")
    return shells


@app.function
def three_j_squared(a, k, b):
    """Square of the 3j symbol (a k b; 0 0 0)."""
    s = a + k + b
    if s % 2 or k < abs(a - b) or k > a + b:
        return 0.0
    f, g = math.factorial, s // 2
    delta = f(s - 2 * a) * f(s - 2 * k) * f(s - 2 * b) / f(s + 1)
    return delta * (f(g) / (f(g - a) * f(g - k) * f(g - b))) ** 2


@app.function
def energy_functional(shells, term=None):
    """Make the energy functional of one configuration and LS term.

    With term=None, the result is the average energy of the configuration. The
    function raises ValueError if it cannot calculate the energy of the term.

    For one open p shell with 2 to 4 electrons, the term is that of the p shell.
    If there are other open shells, their coupling to it uses the average.
    """
    fn = Functional(q=[s.q for s in shells])
    for i, a in enumerate(shells):
        pairs = a.q * (a.q - 1) / 2
        if pairs:
            fn.F[i, i, 0] = pairs
            for k in range(2, 2 * a.l + 1, 2):
                fn.F[i, i, k] = (
                    -pairs * (2 * a.l + 1) / (4 * a.l + 1) * three_j_squared(a.l, k, a.l)
                )
        for j in range(i + 1, len(shells)):
            b = shells[j]
            fn.F[i, j, 0] = a.q * b.q
            for k in range(abs(a.l - b.l), a.l + b.l + 1, 2):
                fn.G[i, j, k] = -0.5 * a.q * b.q * three_j_squared(a.l, k, b.l)

    if term is None:
        return fn
    open_p = [i for i, s in enumerate(shells) if s.l == 1 and s.q in P_TERMS]
    open_s = [i for i, s in enumerate(shells) if s.l == 0 and s.q == 1]
    if len(open_p) == 1:
        i = open_p[0]
        table = P_TERMS[shells[i].q]
        if term not in table:
            raise ValueError(f"Term {term} is not in {sorted(table)}.")
        fn.F[i, i, 2] += table[term]
    elif not open_p and len(open_s) == 2 and all(
        s.q == s.capacity for i, s in enumerate(shells) if i not in open_s
    ):
        if term not in SS_TERMS:
            raise ValueError(f"Term {term} is not in {sorted(SS_TERMS)}.")
        fn.G[open_s[0], open_s[1], 0] += SS_TERMS[term]
    else:
        # Full shells, or one electron or one hole: there is only one term.
        partial = [s for s in shells if 0 < s.q < s.capacity]
        if len(partial) > 1 or any(s.q not in (1, s.capacity - 1) for s in partial):
            raise ValueError(
                f"Term {term} is not available for this configuration. "
                "Use no term to get the average energy."
            )
        only = f"2{L_LETTERS[partial[0].l].upper()}" if partial else "1S"
        if term != only:
            raise ValueError(f"Term {term} is not possible. The only term is {only}.")
    return fn


@app.function
def mix_functionals(a, b, c, coupling, pair):
    """Weighted functional of two configurations with the same orbitals.

    The interaction c1 c2 <1|H|2> adds a G^1(2s, 2p) term.
    """
    w1, w2 = c[0] ** 2, c[1] ** 2
    fn = Functional(q=[w1 * x + w2 * y for x, y in zip(a.q, b.q)])
    for name in ("F", "G"):
        da, db = getattr(a, name), getattr(b, name)
        getattr(fn, name).update(
            {k: w1 * da.get(k, 0.0) + w2 * db.get(k, 0.0) for k in da.keys() | db.keys()}
        )
    key = (*pair, 1)
    fn.G[key] = fn.G.get(key, 0.0) + 2 * c[0] * c[1] * coupling
    return fn


@app.class_definition
class Grid:
    """Logarithmic radial grid: rho = ln(Z r), with constant step h.

    The program stores y = P / sqrt(r). The radial equation for y has no
    first derivative, so the Numerov method applies.
    """

    def __init__(self, Z, h=0.02, rho_min=-12.0, r_max=150.0):
        self.Z, self.h = Z, h
        n = int((math.log(Z * r_max) - rho_min) / h) + 1
        self.r = np.exp(rho_min + h * np.arange(n)) / Z
        self.r2 = self.r**2

    def integrate(self, f):
        """Integral of f dr. The trapezoid rule in rho is very accurate here."""
        return self.h * float(np.sum(f * self.r))

    def overlap(self, a, b):
        return self.h * float(np.sum(self.r2 * a * b))

    def hartree_y(self, a, b, k):
        """Y^k(ab; r) = r * integral of r_<^k / r_>^(k+1) P_a P_b ds."""
        r, density = self.r, self.r2 * a * b  # P_a P_b ds = density d(rho)
        inner = self._cumulative(density * r**k)
        outer = self._cumulative(density / r ** (k + 1))
        return inner / r**k + r ** (k + 1) * (outer[-1] - outer)

    def _cumulative(self, f):
        """Fourth-order cumulative integral in rho."""
        g = np.concatenate(([0.0], f, [0.0]))
        steps = self.h / 24 * (-g[:-3] + 13 * g[1:-2] + 13 * g[2:-1] - g[3:])
        return np.concatenate(([0.0], np.cumsum(steps)))

    def kinetic(self, a, b, l):
        """Kinetic energy integral <a|T|b>, from the first derivatives of y."""
        c = l + 0.5
        product = self._slope(a, c) * self._slope(b, c) + c**2 * a * b
        # Below the first grid point, y is proportional to r^(l + 1/2).
        tail = product[0] / math.expm1(2 * c * self.h)
        return 0.5 * self.h * float(np.sum(product) + tail)

    def _slope(self, y, c):
        """Eighth-order derivative dy/d(rho)."""
        p = np.pad(y, 4)
        p[:4] = y[0] * math.exp(-self.h * c) ** np.arange(4, 0, -1)
        n = len(p)
        total = np.zeros_like(y)
        for m, weight in enumerate((672, -168, 32, -3), start=1):
            total += weight * (p[4 + m : n - 4 + m] - p[4 - m : n - 4 - m])
        return total / (840 * self.h)


@app.function
def screened_hydrogenic(grid, n, l, z_eff):
    """Hydrogen-like function for the nuclear charge z_eff, as y = P/sqrt(r)."""
    x = 2 * z_eff * grid.r / n
    term = np.ones_like(x)
    series = term.copy()
    for k in range(n - l - 1):
        term = term * (-(n - l - 1 - k)) * x / ((2 * l + 2 + k) * (k + 1))
        series = series + term
    y = x ** (l + 1) * np.exp(-x / 2) * series / np.sqrt(grid.r)
    return y / math.sqrt(grid.overlap(y, y))


@app.function
def slater_screening(shells):
    """Estimate the screening constants with the rules of Slater."""
    sigma = []
    for i, a in enumerate(shells):
        s = 0.0
        for j, b in enumerate(shells):
            count = b.q - (i == j)
            same_group = a.n == b.n and (a.l < 2) == (b.l < 2) and (a.l < 2 or a.l == b.l)
            if same_group:
                s += count * (0.30 if a.n == 1 else 0.35)
            elif b.n < a.n or (b.n == a.n and b.l < a.l):
                s += count * (0.85 if a.l < 2 and b.n == a.n - 1 else 1.0)
        sigma.append(s)
    return sigma


@app.class_definition
class RadialSolver:
    """Hartree-Fock operator and radial solver for one set of shells."""

    def __init__(self, grid, shells):
        self.grid, self.shells = grid, shells

    def fields(self, fn, y, i):
        """Local potential and exchange function for shell i (Eq. 2).

        The input orbitals fix the two results. As the paper specifies, the
        exchange term is a function that is added to the equation. It is not a
        multiplicative potential.
        """
        g, q = self.grid, fn.q[i]
        potential = -self.grid.Z / g.r
        exchange = np.zeros_like(g.r)
        for (a, b, k), c in fn.F.items():
            if i == a == b:
                potential = potential + 2 * c / q * g.hartree_y(y[i], y[i], k) / g.r
            elif i in (a, b):
                j = b if i == a else a
                potential = potential + c / q * g.hartree_y(y[j], y[j], k) / g.r
        for (a, b, k), c in fn.G.items():
            if i in (a, b):
                j = b if i == a else a
                exchange -= c / q * g.hartree_y(y[i], y[j], k) / g.r * y[j]
        return potential, exchange

    def solve(self, i, potential, exchange, y, eps, constrained):
        """Solve the radial HF equation (Eq. 3) for shell i.

        In rho = ln(Z r) the equation is
            y'' = [(l + 1/2)^2 + 2 r^2 (U - eps)] y - 2 r^2 (X + sum lam_j y_j).

        The Numerov method changes it to a tridiagonal system. Newton steps
        find y, eps, and the Lagrange multipliers together. The conditions are
        <i|i> = 1 and <i|j> = 0 for each j in `constrained`.
        """
        g, h, shell = self.grid, self.grid.h, self.shells[i]
        l, w = shell.l, 2 * g.r2
        # Stop the grid where the orbital has decreased by about exp(-36).
        kappa = np.sqrt(np.maximum(w * (potential - eps) + l * (l + 1), 0.0))
        decay = np.cumsum(kappa[::-1])[::-1]
        classical = np.nonzero(w * (potential - eps) + l * (l + 1) < 0)[0]
        turn = classical[-1] if len(classical) else 0
        past = np.nonzero(h * (decay[turn] - decay[turn:]) > 36.0)[0]
        m = min(turn + past[0], len(g.r)) if len(past) else len(g.r)

        def smooth(v):  # Numerov weighting of a source function
            v = v[:m]
            p = np.concatenate(([0.0], v, [0.0]))
            return h * h / 12 * (p[:-2] + 10 * v + p[2:])

        source = smooth(w * exchange)
        borders = [smooth(w * y[j]) for j in constrained]
        lam = np.zeros(len(constrained))
        out, eps_out = y[i][:m].copy(), eps
        rm = g.r[0] * math.exp(-h)
        head = lambda r: r ** (l + 0.5) * (1 - g.Z * r / (l + 1))
        ratio = head(rm) / head(g.r[0])  # power series at the nucleus

        for _ in range(30):
            f = (l + 0.5) ** 2 + w * (potential - eps_out)
            c = 1 - h * h / 12 * f[:m]
            diag = -(2 + 10 * h * h / 12 * f[:m])
            diag[0] += ratio * (1 - h * h / 12 * ((l + 0.5) ** 2 - 2 * g.Z * rm))
            band = np.zeros((3, m))
            band[0, 1:], band[1], band[2, :-1] = c[1:], diag, c[:-1]
            a_out = diag * out
            a_out[:-1] += c[1:] * out[1:]
            a_out[1:] += c[:-1] * out[:-1]
            residual = a_out + source + sum(
                (x * b for x, b in zip(lam, borders)), np.zeros(m)
            )
            cols = [smooth(w * np.pad(out, (0, len(g.r) - m)))] + borders
            u = solve_banded((1, 1), band, np.column_stack([-residual, *cols]))
            rows = [2 * h * g.r2[:m] * out] + [h * g.r2[:m] * y[j][:m] for j in constrained]
            rhs = [1 - h * np.sum(g.r2[:m] * out**2)]
            rhs += [-h * np.sum(g.r2[:m] * y[j][:m] * out) for j in constrained]
            matrix = np.array([row @ u[:, 1:] for row in rows])
            step = np.linalg.solve(matrix, np.array([row @ u[:, 0] for row in rows]) - rhs)
            change = u[:, 0] - u[:, 1:] @ step
            out = out + change
            eps_out += step[0]
            lam = lam + step[1:]
            size = math.sqrt(h * np.sum(g.r2[:m] * change**2))
            if not math.isfinite(size):
                raise HFError(f"The radial equation for {shell.label} diverged.")
            if size < 1e-11:
                break
        result = np.zeros_like(g.r)
        result[:m] = out
        if g.overlap(result, y[i]) < 0:
            result = -result
        return result, eps_out

    def output_orbital(self, i, potential, exchange, y, eps, constrained):
        """Solve for shell i and make sure that the solution has n-l-1 nodes.

        If the Newton steps go to a different state, start them again from the
        eigenfunction of the local potential that has the correct nodes.
        """
        nodes = self.shells[i].n - self.shells[i].l - 1
        trial = list(y)
        for attempt in range(2):
            try:
                out, eps_out = self.solve(i, potential, exchange, trial, eps, constrained)
                if count_nodes(out, self.grid.r) == nodes and eps_out < 0:
                    return out, eps_out
            except (HFError, np.linalg.LinAlgError, ValueError):
                pass
            if attempt == 0:
                trial[i], eps = self.local_eigenfunction(i, potential, y[i], constrained, y)
        return trial[i], eps

    def local_eigenfunction(self, i, potential, reference, constrained, y):
        """Eigenfunction of the local potential, without the exchange term."""
        g, shell = self.grid, self.shells[i]
        first = int(np.searchsorted(g.r * g.Z, math.exp(-7.0)))
        r = g.r[first:]
        diag = 1 / g.h**2 + 0.5 * (shell.l + 0.5) ** 2 + r**2 * potential[first:]
        index = shell.n - shell.l - 1
        value, vector = eigh_tridiagonal(
            diag / r**2, -0.5 / g.h**2 / (r[1:] * r[:-1]), select="i",
            select_range=(index, index),
        )
        out = np.zeros_like(g.r)
        out[first:] = vector[:, 0] / r
        out[:first] = out[first] * (g.r[:first] / g.r[first]) ** (shell.l + 0.5)
        for j in constrained:
            out -= g.overlap(out, y[j]) * y[j]
        out /= math.sqrt(g.overlap(out, out))
        return (out if g.overlap(out, reference) >= 0 else -out), float(value[0])

    def rotate(self, fn, y, i, j):
        """Rotate orbitals i and j (same l) to make the energy stationary.

        For open shells, this condition is the symmetry of the Lagrange
        multipliers: q_i <j|H_i|i> = q_j <i|H_j|j>. The function finds the
        angle with one secant step.
        """
        def turned(angle):
            new, c, s = list(y), math.cos(angle), math.sin(angle)
            new[i], new[j] = c * y[i] + s * y[j], c * y[j] - s * y[i]
            return new

        def asymmetry(angle):
            new = turned(angle)
            total = 0.0
            for a, b, sign in ((i, j, 1), (j, i, -1)):
                potential, exchange = self.fields(fn, new, a)
                element = self.grid.kinetic(new[a], new[b], self.shells[a].l)
                element += self.grid.overlap(potential * new[a] - exchange, new[b])
                total += sign * fn.q[a] * element
            return total

        delta = 1e-3
        g0, g1 = asymmetry(-delta), asymmetry(delta)
        slope = (g1 - g0) / (2 * delta)
        if abs(slope) < 1e-12:
            return y
        return turned(float(np.clip(-(g0 + g1) / 2 / slope, -0.1, 0.1)))

    def energy(self, fn, y):
        """Total energy and kinetic energy from the radial integrals."""
        g = self.grid
        T = V = 0.0
        for q, s, yi in zip(fn.q, self.shells, y):
            T += q * g.kinetic(yi, yi, s.l)
            V -= q * g.Z * g.h * float(np.sum(g.r * yi**2))
        for (i, j, k), c in fn.F.items():
            V += c * self.slater(y[i], y[i], y[j], y[j], k)
        for (i, j, k), c in fn.G.items():
            V += c * self.slater(y[i], y[j], y[i], y[j], k)
        return T + V, T

    def slater(self, a, b, c, d, k):
        """Slater integral R^k with densities (ab) and (cd)."""
        g = self.grid
        return g.h * float(np.sum(g.r * c * d * g.hartree_y(a, b, k)))


@app.function
def count_nodes(y, r):
    """Count the nodes of P(r).

    The function ignores small lobes outside the main maximum. Exchange and
    the Lagrange multipliers cause these lobes. The outer lobe of a normal
    orbital is always the largest.
    """
    P = y * np.sqrt(r)
    P = P[np.abs(P) > 1e-3 * np.abs(P).max()]
    cuts = np.nonzero(P[1:] * P[:-1] < 0)[0] + 1
    peaks = [np.abs(x).max() for x in np.split(P, cuts)]
    while peaks[-1] < 0.1 * max(peaks):
        peaks.pop()
    return len(peaks) - 1


@app.function
def solve_hf(
    Z,
    configuration,
    term=None,
    sigma=None,
    *,
    second_configuration=False,
    c_start=(1.0, 0.15),
    mixing=0.6,
    tolerance=1e-8,
    max_iterations=200,
    h=0.02,
    r_max=150.0,
):
    """Solve the Hartree-Fock equations for an atom or an ion.

    Z                     nuclear charge
    configuration         for example "1s2 2s2 2p2"
    term                  LS term, for example "3P". None gives the average
                          energy of the configuration.
    sigma                 starting screening constants, one for each shell.
                          None uses the rules of Slater.
    second_configuration  True adds the configuration 2s^2 -> 2p^2 (Eq. 4).
    c_start               starting weights of the two configurations
    mixing                part of the output orbital in the next input orbital
    tolerance             limit for the orbital change ||P_out - P_in||
    h, r_max              step in ln(r) and outer radius of the grid

    The result is an HFResult object. The function raises HFError if the
    iterations do not converge or if an orbital has the wrong number of nodes.
    It raises ValueError if an argument is not valid or if the term energy is not
    available for the configuration.
    """
    shells = parse_configuration(configuration)
    if Z < 1:
        raise ValueError("Z must be 1 or more.")
    if not 0 < mixing <= 1:
        raise ValueError("mixing must be more than 0 and not more than 1.")
    base, second, coupling, pair = None, None, 0.0, None
    if second_configuration:
        shells, base, second, coupling, pair = two_configurations(shells, term)
    else:
        base = energy_functional(shells, term)
    if sigma is None:
        sigma = slater_screening(shells)
    if len(sigma) != len(shells):
        raise ValueError(f"sigma must have {len(shells)} values.")
    if any(s >= Z for s in sigma):
        # Slater rules can screen a negative ion fully. Keep a weak attraction.
        sigma = [min(s, Z - 0.5) for s in sigma]

    grid = Grid(Z, h=h, r_max=r_max)
    solver = RadialSolver(grid, shells)
    y = [screened_hydrogenic(grid, s.n, s.l, Z - x) for s, x in zip(shells, sigma)]
    y = orthonormalize(grid, shells, y)
    start = np.array(y)
    c = np.array(c_start if second else (1.0,), float)
    c /= np.linalg.norm(c)
    count = len(shells)
    eps = np.zeros(count)
    history, converged = [], False

    for iteration in range(max_iterations):
        fn = mix_functionals(base, second, c, coupling, pair) if second else base
        # Two full shells need no multiplier. Other pairs with equal l do.
        partners = {i: [] for i in range(count)}
        for i in range(count):
            for j in range(i + 1, count):
                full = all(fn.q[x] == shells[x].capacity for x in (i, j))
                if shells[i].l == shells[j].l and not full:
                    partners[i].append(j)
                    partners[j].append(i)
        if any(partners.values()):
            y = orthonormalize(grid, shells, y, partners)
        largest = 0.0
        for i in range(count):
            for j in partners[i]:
                # Wait until the orbitals are near the solution.
                if j > i and history and history[-1][1] < 0.05:
                    old = y[i]
                    y = solver.rotate(fn, y, i, j)
                    change = y[i] - old
                    largest = max(largest, math.sqrt(grid.overlap(change, change)))
        for i in range(count):
            potential, exchange = solver.fields(fn, y, i)
            # Rayleigh quotient of the input orbital: a safe first value of eps.
            guess = grid.kinetic(y[i], y[i], shells[i].l)
            guess += grid.overlap(potential * y[i] - exchange, y[i])
            out, eps[i] = solver.output_orbital(
                i, potential, exchange, y, guess, partners[i]
            )
            difference = out - y[i]
            largest = max(largest, math.sqrt(grid.overlap(difference, difference)))
            y[i] = (1 - mixing) * y[i] + mixing * out
            y[i] = y[i] / math.sqrt(grid.overlap(y[i], y[i]))
        if second:
            energy, kinetic, c = solve_weights(solver, base, second, coupling, pair, y, c)
        else:
            energy, kinetic = solver.energy(base, y)
        history.append((energy, largest))
        if largest < tolerance:
            converged = True
            break

    if not converged:
        raise HFError(
            f"No convergence after {max_iterations} iterations. The last orbital "
            f"change is {largest:.1e}. Change sigma or decrease mixing."
        )
    for s, yi in zip(shells, y):
        nodes = count_nodes(yi, grid.r)
        if nodes != s.n - s.l - 1:
            raise HFError(
                f"The {s.label} solution has {nodes} nodes. The correct number is "
                f"{s.n - s.l - 1}. Change the starting screening constants."
            )
    fn = mix_functionals(base, second, c, coupling, pair) if second else base
    root = np.sqrt(grid.r)
    y = np.array([yi * np.sign(yi[0]) for yi in y])
    return HFResult(
        Z=Z, shells=shells, term=term or "average", energy=energy, kinetic=kinetic,
        eps=eps.copy(), P=y * root, P_start=start * root, r=grid.r,
        r_mean=np.array([grid.overlap(grid.r * yi, yi) for yi in y]),
        occupations=np.array(fn.q, float), weights=c, history=history,
        converged=converged,
    )


@app.function
def orthonormalize(grid, shells, y, partners=None):
    """Gram-Schmidt procedure for shells with equal l.

    With `partners`, the procedure applies only to those pairs. The orbitals of
    two full shells are orthogonal without a constraint.
    """
    done = []
    for i, yi in enumerate(y):
        for j in range(i):
            if shells[j].l == shells[i].l and (partners is None or j in partners[i]):
                yi = yi - grid.overlap(done[j], yi) * done[j]
        done.append(yi / math.sqrt(grid.overlap(yi, yi)))
    return done


@app.function
def two_configurations(shells, term):
    """Prepare the pair 2s^2 2p^N and 2p^(N+2) for the MCHF method.

    The coupling is <2s^2 2p^N|H|2p^(N+2)> = b G^1(2s, 2p), with
    b = (1/3) sqrt[(Q - M)(Q + M + 1)]. Q and M are the quasi-spin numbers
    of the p shell. For the 3P and 1D terms of carbon, b = 1/3.
    """
    n = 2  # For n = 3 the iterations converge too slowly.
    s = next((i for i, x in enumerate(shells) if (x.n, x.l) == (n, 0)), None)
    p = next((i for i, x in enumerate(shells) if (x.n, x.l) == (n, 1)), None)
    if s is None or shells[s].q != 2 or any(x.n > n for x in shells):
        raise ValueError(
            "The second configuration needs a full 2s shell and no shell with n > 2."
        )
    N = shells[p].q if p is not None else 0
    if p is None:
        shells = shells + [Shell(n, 1, 0)]
        p = len(shells) - 1
    if N > 4:
        raise ValueError(f"p{N} cannot accept two more electrons.")
    if term not in P_SENIORITY[N]:
        raise ValueError(
            f"The second configuration needs a term of p{N}: {sorted(P_SENIORITY[N])}."
        )
    Q, M = (3 - P_SENIORITY[N][term]) / 2, (N - 3) / 2
    coupling = math.sqrt(max((Q - M) * (Q + M + 1), 0.0)) / 3
    if coupling == 0:
        raise ValueError(f"p{N + 2} has no {term} term, so there is no interaction.")
    upper = [Shell(x.n, x.l, {s: 0, p: N + 2}.get(i, x.q)) for i, x in enumerate(shells)]
    first = energy_functional(shells, term)
    second = energy_functional(upper, term)
    return shells, first, second, coupling, (min(s, p), max(s, p))


@app.function
def solve_weights(solver, base, second, coupling, pair, y, c_old):
    """Find the weights c1 and c2 from the 2 x 2 energy matrix."""
    e1, t1 = solver.energy(base, y)
    e2, t2 = solver.energy(second, y)
    a, b = y[pair[0]], y[pair[1]]
    e12 = coupling * solver.slater(a, b, a, b, 1)
    values, vectors = np.linalg.eigh([[e1, e12], [e12, e2]])
    c = vectors[:, 0] * np.sign(vectors[0, 0])
    return float(values[0]), c[0] ** 2 * t1 + c[1] ** 2 * t2, c


@app.function
def table(result, eps_ref=None, sigma_ref=None):
    """Rows for a display table. The reference values are optional."""
    rows = []
    for i, s in enumerate(result.shells):
        row = {"Shell": s.label, "ε (hartree)": f"{result.eps[i]:.4f}"}
        if eps_ref:
            row["ε, paper"] = f"{eps_ref[i]:.3f}"
        row["σ"] = f"{result.sigma[i]:.4f}"
        if sigma_ref:
            row["σ, paper"] = f"{sigma_ref[i]:.3f}"
        row["⟨r⟩ (bohr)"] = f"{result.r_mean[i]:.4f}"
        row["Occupation"] = f"{result.occupations[i]:.3f}"
        rows.append(row)
    return rows


@app.function
def plot_orbitals(result, title):
    """Plot the starting and the self-consistent radial functions."""
    styles = {"s": "-", "p": "--", "d": "-."}
    colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#56B4E9", "#7A5C00"]
    fig, ax = plt.subplots(figsize=(6.8, 4), layout="constrained")
    for i, s in enumerate(result.shells):
        color, ls = colors[i % len(colors)], styles.get(L_LETTERS[s.l], ":")
        sign = np.sign(result.P[i] @ result.P_start[i])
        ax.plot(result.r, sign * result.P_start[i], color="0.6", ls=ls, lw=1)
        ax.plot(result.r, result.P[i], color=color, ls=ls, lw=2, label=s.label)
    ax.plot([], [], color="0.6", lw=1, label="starting function")
    ax.axhline(0, color="0.8", lw=0.8, zorder=0)
    ax.set_xlim(0, 3.2 * max(result.r_mean))
    ax.set_xlabel("Distance from the nucleus, r (bohr)")
    ax.set_ylabel("Radial function, P(r) = r R(r) (bohr$^{-1/2}$)")
    ax.set_title(title, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    return fig


@app.function
def plot_convergence(result, title):
    """Plot the largest orbital change for each iteration."""
    fig, ax = plt.subplots(figsize=(6.8, 3.2), layout="constrained")
    change = [x[1] for x in result.history]
    ax.semilogy(range(1, len(change) + 1), change, "o-", color="#0072B2", ms=4)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Largest ‖P(output) − P(input)‖")
    ax.set_title(title, loc="left")
    ax.grid(axis="y", color="0.9")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    return fig


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Hartree-Fock theory for atoms

    This notebook implements the numerical Hartree-Fock (HF) method in
    [Bagus and Mallow, *Lat. Am. J. Phys. Educ.* **20**(1), 1303 (2026)](http://www.lajpe.org/mar26/20_1_03.pdf).
    It calculates the carbon results in Tables I to IV of the paper. It then does
    some of the sample projects.

    ## The equations

    Each electron moves in the field of the nucleus and in the average field of the
    other electrons. In atomic units, the effective Hamiltonian is Eq. (2) of the paper:

    $$
    H_\text{eff}\,\varphi_i(1) = \Big(-\tfrac12\nabla_1^2 - \tfrac{Z}{r_1}\Big)\varphi_i(1) +
    \sum_j\Big[\int\!\frac{|\varphi_j(2)|^2}{r_{12}}\,dv_2\Big]\varphi_i(1) -
    \sum_j\Big[\int\!\frac{\varphi_j^*(2)\,\varphi_i(2)}{r_{12}}\,dv_2\Big]\varphi_j(1)
    $$

    The orbitals are solutions of $H_\text{eff}\,\varphi_i=\varepsilon_i\,\varphi_i$, Eq. (3).
    The second term is the Coulomb term. The third term is the exchange term.
    Exchange occurs only between electrons with the same spin.

    ## The method

    1. Use the central field approximation. Only the radial function $P(r)=r\,R(r)$ is unknown.
    2. Start with hydrogen-like functions for the charge $Z_\text{eff}=Z-\sigma$.
    3. Calculate the Coulomb and exchange terms from the input orbitals.
    4. Solve the radial equation for each output orbital.
    5. Compare the output orbitals with the input orbitals.
    6. If they are different, mix them and go back to step 3.

    ## Details that the paper does not specify

    | Item | Selection in this notebook |
    |---|---|
    | Grid | Constant step in $\ln r$ |
    | Radial equation | Numerov method, with Newton steps for $P$ and $\varepsilon$ |
    | Orthogonality | Lagrange multipliers for shells with the same $l$ |
    | Final $\sigma$ | $\sigma = Z - \langle r\rangle_\text{H}/\langle r\rangle$, with $\langle r\rangle_\text{H}=[3n^2-l(l+1)]/2$ |

    The paper does not define the final $\sigma$. The definition in the table is an
    inference. It gives all the $\sigma$ values in Tables II and III.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Carbon with one configuration

    The configuration is $1s^2 2s^2 2p^2$ and the term is $^3P$. The starting values of
    $\sigma$ are those in Table I: 0.3, 3.25, and 3.25.
    """)
    return


@app.cell
def _():
    carbon = solve_hf(6, "1s2 2s2 2p2", "3P", sigma=[0.3, 3.25, 3.25])
    return (carbon,)


@app.cell(hide_code=True)
def _(carbon):
    mo.vstack([
        mo.md("**Comparison with Table II**"),
        mo.ui.table(
            table(carbon, (-11.326, -0.706, -0.433), (0.412, 2.225, 3.084)),
            selection=None,
        ),
        mo.md(
            f"Total energy: **{carbon.energy:.5f} hartree**. The paper gives −37.6886. "
            f"The iterations converged in {len(carbon.history)} steps. "
            f"The virial ratio −V/T is {carbon.virial:.8f}. The exact value is 2."
        ),
        plot_orbitals(carbon, "Self-consistent orbitals of carbon, ³P"),
        plot_convergence(carbon, "Convergence of the carbon calculation"),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Carbon with two configurations

    The multiconfiguration (MCHF) wave function is Eq. (4) of the paper:

    $$\psi = c_1\,|1s^2 2s^2 2p^2\;{}^3P\rangle + c_2\,|1s^2 2p^4\;{}^3P\rangle,\qquad c_1^2+c_2^2=1$$

    The variational principle applies to the orbitals and to the weights. The two
    configurations interact through $\tfrac13 G^1(2s,2p)$. The starting weights are
    $c_1=1$ and $c_2=0.15$, as in the paper.
    """)
    return


@app.cell
def _():
    carbon_mc = solve_hf(
        6, "1s2 2s2 2p2", "3P", sigma=[0.3, 3.25, 3.25], second_configuration=True
    )
    return (carbon_mc,)


@app.cell(hide_code=True)
def _(carbon, carbon_mc):
    _gain = carbon.energy - carbon_mc.energy
    mo.vstack([
        mo.md("**Comparison with Tables III and IV**"),
        mo.ui.table(
            table(carbon_mc, (-11.316, -0.721, -0.445), (0.380, 2.220, 3.064)),
            selection=None,
        ),
        mo.ui.table([
            {"Quantity": "Total energy (hartree)", "This notebook": f"{carbon_mc.energy:.5f}", "Paper": "-37.7060"},
            {"Quantity": "Energy decrease (hartree)", "This notebook": f"{_gain:.5f}", "Paper": "0.0174"},
            {"Quantity": "Energy decrease (eV)", "This notebook": f"{_gain * HARTREE_EV:.3f}", "Paper": "0.47"},
            {"Quantity": "c₁", "This notebook": f"{carbon_mc.weights[0]:.4f}", "Paper": "0.989"},
            {"Quantity": "c₂", "This notebook": f"{carbon_mc.weights[1]:.4f}", "Paper": "-0.149"},
            {"Quantity": "2s occupation", "This notebook": f"{carbon_mc.occupations[1]:.3f}", "Paper": "1.956"},
            {"Quantity": "2p occupation", "This notebook": f"{carbon_mc.occupations[2]:.3f}", "Paper": "2.044"},
        ], selection=None),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Helium and lithium

    The syllabus in the paper includes the ground state and the first excited state of
    helium and lithium.
    """)
    return


@app.cell(hide_code=True)
def _():
    _states = [
        ("He, ground state", 2, "1s2", "1S"),
        ("He, first excited state", 2, "1s1 2s1", "3S"),
        ("Li, ground state", 3, "1s2 2s1", "2S"),
        ("Li, first excited state", 3, "1s2 2p1", "2P"),
    ]
    _rows, _ground = [], {}
    for _name, _Z, _conf, _term in _states:
        _r = solve_hf(_Z, _conf, _term)
        _ground.setdefault(_Z, _r.energy)
        _rows.append({
            "State": _name,
            "Configuration": f"{_conf} {_term}",
            "Energy (hartree)": f"{_r.energy:.6f}",
            "Excitation (eV)": f"{(_r.energy - _ground[_Z]) * HARTREE_EV:.3f}",
        })
    mo.ui.table(_rows, selection=None)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Project: ionization energy

    The theorem of Koopmans (KT) uses $-\varepsilon_{nl}$ as the ionization energy. The
    remaining orbitals do not change. The ΔSCF method does one calculation for the atom
    and one for the ion. It then subtracts the total energies. The orbitals of the ion
    relax, so ΔSCF gives a smaller energy than KT in this table.

    For the C 1s hole, the calculation uses the average energy of the $^4P$ and $^2P$
    states of the ion.
    """)
    return


@app.cell(hide_code=True)
def _(carbon):
    _cases = [
        ("Ne 2p", solve_hf(10, *GROUND[9]), "2p", solve_hf(10, "1s2 2s2 2p5", "2P")),
        ("Ne 1s", solve_hf(10, *GROUND[9]), "1s", solve_hf(10, "1s1 2s2 2p6", "2S")),
        ("C 2p", carbon, "2p", solve_hf(6, "1s2 2s2 2p1", "2P")),
        ("C 1s", carbon, "1s", solve_hf(6, "1s1 2s2 2p2", "3P")),
    ]
    mo.ui.table([
        {
            "Electron": _name,
            "KT (eV)": f"{-_atom.eps[_atom.index(_nl)] * HARTREE_EV:.2f}",
            "ΔSCF (eV)": f"{(_ion.energy - _atom.energy) * HARTREE_EV:.2f}",
            "Relaxation (eV)": f"{(-_atom.eps[_atom.index(_nl)] - _ion.energy + _atom.energy) * HARTREE_EV:.2f}",
        }
        for _name, _atom, _nl, _ion in _cases
    ], selection=None)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Projects: isoelectronic sequence and electron speed

    The ions in the first table have the carbon configuration. The orbitals contract when
    $Z$ increases.

    The second part estimates the speed of a 1s electron. The paper sets the Coulomb force
    equal to the centripetal force. In atomic units this gives
    $v/c = \alpha\sqrt{Z_\text{eff}/\langle r\rangle}$. When $v/c$ is not small, the
    Schrödinger equation is not sufficient and the Dirac-Fock method is necessary.
    """)
    return


@app.cell(hide_code=True)
def _():
    _ions = [("C", 6), ("N⁺", 7), ("O²⁺", 8), ("F³⁺", 9), ("Ne⁴⁺", 10)]
    _rows = []
    for _name, _Z in _ions:
        _r = solve_hf(_Z, "1s2 2s2 2p2", "3P")
        _rows.append(
            {"Ion": _name, "Energy (hartree)": f"{_r.energy:.4f}"}
            | {f"⟨r⟩ {_l} (bohr)": f"{_v:.4f}" for _l, _v in zip(_r.labels, _r.r_mean)}
        )
    _speed = []
    for _i in (1, 5, 9, 13, 17):
        _r = solve_hf(_i + 1, *GROUND[_i])
        _speed.append({
            "Atom": ELEMENTS[_i],
            "Z": _i + 1,
            "⟨r⟩ 1s (bohr)": f"{_r.r_mean[0]:.4f}",
            "v/c": f"{ALPHA * math.sqrt((_r.Z - _r.sigma[0]) / _r.r_mean[0]):.3f}",
        })
    mo.vstack([mo.ui.table(_rows, selection=None), mo.ui.table(_speed, selection=None)])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Do your own calculation

    Select an atom. To calculate an ion or an excited state, change the configuration
    and the term. Clear the term to get the average energy of the configuration.
    Term energies are available for one open $p$ shell and for two open $s$ shells
    ($^3S$ only). For other open shells, clear the term.
    """)
    return


@app.cell(hide_code=True)
def _():
    atom_ui = mo.ui.dropdown(ELEMENTS, value="O", label="Atom")
    atom_ui
    return (atom_ui,)


@app.cell(hide_code=True)
def _(atom_ui):
    _conf, _term = GROUND[ELEMENTS.index(atom_ui.value)]
    conf_ui = mo.ui.text(value=_conf, label="Configuration", full_width=True)
    term_ui = mo.ui.text(value=_term, label="Term")
    mixing_ui = mo.ui.slider(0.1, 1.0, 0.1, value=0.6, label="Mixing", show_value=True)
    second_ui = mo.ui.checkbox(label="Add the configuration 2s² → 2p²")
    mo.vstack([conf_ui, mo.hstack([term_ui, mixing_ui, second_ui], justify="start")])
    return conf_ui, mixing_ui, second_ui, term_ui


@app.cell(hide_code=True)
def _(atom_ui, conf_ui, mixing_ui, second_ui, term_ui):
    try:
        _r = solve_hf(
            ELEMENTS.index(atom_ui.value) + 1,
            conf_ui.value,
            term_ui.value.strip() or None,
            mixing=mixing_ui.value,
            second_configuration=second_ui.value,
        )
        _w = f" Weights: c₁ = {_r.weights[0]:.4f}, c₂ = {_r.weights[1]:.4f}." if second_ui.value else ""
        _view = mo.vstack([
            mo.md(
                f"Total energy: **{_r.energy:.6f} hartree** in {len(_r.history)} iterations. "
                f"Virial ratio: {_r.virial:.7f}.{_w}"
            ),
            mo.ui.table(table(_r), selection=None),
            plot_orbitals(_r, f"{atom_ui.value}: {conf_ui.value} {term_ui.value}"),
        ])
    except (ValueError, HFError) as _error:
        _view = mo.callout(mo.md(f"**No result.** {_error}"), kind="warn")
    _view
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Accuracy check

    The reference energies are independent, fully numerical HF results. The values for He,
    Li⁺, and Be are from [arXiv:1810.11651](https://arxiv.org/pdf/1810.11651). The values for
    Ne, Mg, and Ar are from [arXiv:2202.00647](https://arxiv.org/pdf/2202.00647).
    """)
    return


@app.cell(hide_code=True)
def _():
    _refs = [
        ("He", 2, "1s2", -2.861679996), ("Li⁺", 3, "1s2", -7.236415201),
        ("Be", 4, "1s2 2s2", -14.573023168), ("Ne", 10, GROUND[9][0], -128.547098109),
        ("Mg", 12, GROUND[11][0], -199.614636425), ("Ar", 18, GROUND[17][0], -526.817512803),
    ]
    _rows = []
    for _name, _Z, _conf, _ref in _refs:
        _e = solve_hf(_Z, _conf).energy
        _rows.append({
            "Atom": _name, "This notebook (hartree)": f"{_e:.7f}",
            "Reference (hartree)": f"{_ref:.7f}", "Difference (hartree)": f"{_e - _ref:+.1e}",
        })
    mo.ui.table(_rows, selection=None)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Limits

    - The method is nonrelativistic. It does not include the Dirac-Fock equations of
      Section IV of the paper.
    - The two-configuration option includes only $2s^2 \rightarrow 2p^2$.
    - Term energies are available for one open $p$ shell and for two open $s$ shells ($^3S$).
    - If the starting $\sigma$ values are not good, the iterations can fail to converge.
      The program then shows an error and gives no result.
    """)
    return


if __name__ == "__main__":
    app.run()
