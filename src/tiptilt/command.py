"""One path from a field to a mirror command.

:class:`CommandPath` holds every command that is worth giving for one field: the best at
each price, which is also the least for each amount of light that is left. It takes the
answer of the mirror as a function, so a mirror too large for a matrix, two mirrors and
several channels are no other case. The loop that measures a field and gives a command
is the caller's, or :class:`tiptilt.dark_hole.DarkHoleLoop`.
"""

import equinox as eqx
import equinox.internal as eqxi
import jax
import jax.numpy as jnp
from hwoutils.leaves import as_float_leaf
from hwoutils.linalg import svd
from hwoutils.numerics import eps, safe_sqrt
from jax import Array
from jax.lax import stop_gradient
from optixstuff.star_field import StarField

__all__ = ["CommandPath"]


def _flat(tree):
    """Lay a tree of real or complex arrays out as one real vector."""
    leaves = [jnp.ravel(leaf) for leaf in jax.tree.leaves(tree)]
    parts = [(x.real, x.imag) if jnp.iscomplexobj(x) else (x,) for x in leaves]
    return jnp.concatenate([part for pair in parts for part in pair])


def _unit(vector, least):
    """Return the direction and the length of a vector, zero where that is rounding."""
    length = jnp.linalg.norm(vector)
    length = jnp.where(length > least, length, 0.0)
    return vector / jnp.where(length > 0, length, jnp.inf), length


class CommandPath(eqx.Module):
    """The commands that take a field away, from the least to the best.

    A command ``c`` leaves the light ``sum(weights * |field + answer(c)|**2)``. For each
    price of a command, the ridge, one command makes that light plus ``ridge * |c|**2``
    least. No smaller command leaves as little light as this one. All of these lie on
    one path, from no command at an infinite ridge to the least light at a ridge of
    zero::

        path = CommandPath.build(star, star.field, mirror, hole)
        nm = path.for_light(1e-3)  # the least command that leaves 1e-3 electrons/s
        nm = path.at_ridge(2.0)  # the best one at 2 electrons/s for each nm squared

    **No matrix of the mirror is formed.** For K steps the path uses K response
    products and K + 1 transpose products, including the initial direction
    (Golub-Kahan bidiagonalization, as in the LSQR of Paige and Saunders 1982). The
    lower the ridge, the more steps a command needs. With as many steps as modes the
    path is complete.

    **It says what its steps miss.** :attr:`least_light` is the light that no command
    of this path takes away. :meth:`miss_nm` is an upper bound on the distance from a
    command to the one of the complete path at the same ridge. :meth:`at_ridge` and
    :meth:`for_light` refuse a command for which that bound is above ``rtol`` of its
    size.

    Differentiate in the ridge or target light in the interior of the path. In the
    star, the field and the weights they are refused, and
    :func:`tiptilt.dark_hole.conjugate` has them.

    Attributes:
        along_nm: Command directions, shape ``(K + 1, A)``, for A modes
            and K steps (at most A).
        strengths: Size of the answer to each, falling, ``(K + 1,)``. The last one is
            zero and stands for the light that no step reaches.
        parts: The weighted field along each of these answers.
        beyond: What each direction adds to the residual of the equations.
    """

    along_nm: Array
    strengths: Array
    parts: Array
    beyond: Array

    @classmethod
    def build(
        cls, star: StarField, field, names, weights=1.0, *, steps=100
    ) -> "CommandPath":
        """Lay the path for a star's field.

        Args:
            star: The star's field. Only its response is read. The modes of two mirrors
                are names like any other, and channels are copies along the first axis.
            field: The field to take away, shape ``(C, ny, nx)``. With the field at the
                present command the path gives the change of it.
            names: The modes that may be commanded.
            weights: Nonnegative pixel weights broadcast to the field, 1 by default.
                Set these to zero outside the hole.
            steps: Largest number of steps, 100 by default.
        """
        rows, still = star.places(names), jnp.zeros(len(star.names))
        slope, root = star.linear_map(), safe_sqrt(as_float_leaf(weights))

        def answer(command):
            return root * slope(still.at[rows].set(command, unique_indices=True))

        return cls.from_map(answer, root * field, len(rows), steps=steps)

    @classmethod
    def from_map(cls, answer, field, size: int, *, steps=100) -> "CommandPath":
        """Lay the path for any linear answer to a command.

        Args:
            answer: Linear function from ``(size,)`` nm to the change of the field.
            field: What to take away: arrays, real or complex, in the tree and with the
                weights that ``answer`` returns.
            size: Number of modes.
            steps: Largest number of steps, 100 by default.
        """
        steps, field = min(steps, size), _flat(field)
        rounding = 10 * eps(field)

        def push(command):
            return _flat(answer(command))

        pull = jax.linear_transpose(push, jnp.zeros(size, field.dtype))

        def step(carry, k):
            v, u, alpha, basis, top = carry
            basis = basis.at[k].set(v)
            u, beta = _unit(push(v) - alpha * u, rounding * top)
            v = pull(u)[0] - beta * v
            for _ in range(2):  # rounding would bring directions back
                v = v - (basis @ v) @ basis
            v, after = _unit(v, rounding * top)
            top = jnp.maximum(top, jnp.maximum(beta, after))
            return (v, u, after, basis, top), (alpha, beta)

        u, start = _unit(field, 0.0)
        v, alpha = _unit(pull(u)[0], 0.0)
        carry = v, u, alpha, jnp.zeros((steps, size), field.dtype), alpha
        carry, (alphas, betas) = jax.lax.scan(step, carry, jnp.arange(steps))
        _, _, after, basis, _ = carry
        # A column of zeros stands for the part of the field that no command answers.
        small = jnp.diag(jnp.append(alphas, 0)) + jnp.diag(betas, -1)
        left, strengths, right = svd(small)
        strengths = strengths * (strengths > rounding * strengths[0])
        right = right[:, :-1]
        path = (
            right @ basis,
            strengths,
            start * left[0],
            after * betas[-1] * right[:, -1],
        )
        return cls(*eqxi.nondifferentiable(path, name="The path of a field"))

    def _along(self, ridge):
        """Return the command as a multiple of each direction."""
        reached = self.strengths > 0
        price = jnp.where(reached, self.strengths**2 + ridge, 1.0)
        return -self.strengths * self.parts / price

    def light(self, ridge) -> Array:
        """Return the light that the command of a ridge leaves."""
        # No quotient by the ridge, so the slope is finite where it is zero.
        moved = (self.strengths > 0) & (ridge < jnp.inf)
        price = jnp.where(moved, ridge, 1.0)
        left = price / (price + jnp.where(moved, self.strengths**2, 0.0))
        return jnp.sum((self.parts * left) ** 2)

    @property
    def least_light(self) -> Array:
        """The light that is left without a ridge. More steps may leave less."""
        return self.light(0.0)

    def miss_nm(self, ridge) -> Array:
        """Return a bound on the distance to the command of the complete path.

        The command solves the normal equations but for a residual that the path knows,
        and no direction of the mirror takes that times more than ``1 / ridge``. At a
        wanted light the same bound ``m`` holds for the stroke: a command of size ``s``
        is at most ``s - sqrt(s**2 - m**2)`` larger than need be.
        """
        residual = jnp.abs(self._along(ridge) @ self.beyond)
        return residual / jnp.where(residual > 0, ridge, 1.0)

    def at_ridge(self, ridge, *, rtol=1e-2) -> Array:
        """Return the best command at a price.

        Args:
            ridge: Nonnegative price per squared nm of command, in electrons
                per second per nm squared for a star's field.
            rtol: Largest :meth:`miss_nm` over the size of the command. Above it an
                error is raised. The default is 0.01. Increase ``steps`` to improve
                the approximation.

        Returns:
            Coefficients in nm, in the order of the names.
        """
        ridge = as_float_leaf(ridge)
        command = self._along(ridge) @ self.along_nm
        miss = self.miss_nm(ridge)
        # No command misses nothing, also where any rtol will do.
        near = (miss == 0) | (miss <= rtol * jnp.linalg.norm(command))
        return eqx.error_if(
            command,
            ~(near & (ridge >= 0)),
            "the path has too few steps for a command at this ridge: build it with "
            "more, ask for a higher ridge or more light, or allow a larger rtol",
        )

    def ridge_for(self, light) -> Array:
        """Return the ridge whose command leaves this much light.

        Args:
            light: Wanted light in the unit of the weighted square of the field,
                strictly above :attr:`least_light` unless the initial field already
                meets the target. Use ``at_ridge(0.0)`` for the unregularized
                endpoint.

        Returns:
            The ridge, infinite where the field has no more light than that.
        """
        light, start = as_float_leaf(light), jnp.sum(self.parts**2)
        met = light >= start
        light = eqx.error_if(
            light,
            ~(met | (light > self.least_light)),
            "the steps of this path cannot leave so little light: see least_light",
        )
        light = jnp.where(met, (start + self.least_light) / 2, light)
        # Two ridges between which it lies, from bounds on the sum in light().
        wanted, reached = stop_gradient(light), self.strengths > 0
        power, squares = self.parts**2 * reached, self.strengths**2
        least = jnp.min(jnp.where(reached, squares, squares[0]))
        low = least * jnp.sqrt((wanted - self.least_light) / jnp.sum(power))
        high = 2 * jnp.sum(power * squares) / (start - wanted)

        def halve(_, ends):
            middle = (ends[0] + ends[1]) / 2
            above = self.light(jnp.exp(middle)) > wanted
            return jnp.where(above, ends[0], middle), jnp.where(above, middle, ends[1])

        ends = jax.lax.fori_loop(0, 60, halve, (jnp.log(low), jnp.log(high)))
        ridge = jnp.exp(ends[0])
        # Each last step along the slope also carries one more order of derivatives.
        for _ in range(2):
            ridge = ridge - (self.light(ridge) - light) / jax.grad(self.light)(ridge)
        return jnp.where(met, jnp.inf, ridge)

    def for_light(self, light, *, rtol=1e-2) -> Array:
        """Return the least command that leaves no more than this light.

        The arguments are those of :meth:`ridge_for` and :meth:`at_ridge`. A field that
        has no more light than that needs no command.
        """
        return self.at_ridge(self.ridge_for(light), rtol=rtol)
