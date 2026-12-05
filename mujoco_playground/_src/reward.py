# Copyright 2025 DeepMind Technologies Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""A port of dm_control.utils.rewards to JAX."""

import math
import numbers
import warnings

import jax.numpy as jp

from mujoco_playground._src import softjax as sj

# The value returned by tolerance() at `margin` distance from `bounds` interval.
_DEFAULT_VALUE_AT_MARGIN = 0.1


def _sigmoids(x, value_at_1, sigmoid, softness=0.0, st_enable=False):
  if sigmoid in ("cosine", "linear", "quadratic"):
    if not 0 <= value_at_1 < 1:
      raise ValueError(
          "`value_at_1` must be nonnegative and smaller than 1, got "
          f"{value_at_1}."
      )
  else:
    if not 0 < value_at_1 < 1:
      raise ValueError(
          f"`value_at_1` must be strictly between 0 and 1, got {value_at_1}."
      )

  if sigmoid == "gaussian":
    scale = sj.sqrt(-2 * sj.log(value_at_1))
    return jp.exp(-0.5 * (x * scale) ** 2)

  elif sigmoid == "hyperbolic":
    scale = jp.arccosh(sj.div(1, value_at_1))
    return sj.div(1, jp.cosh(x * scale))

  elif sigmoid == "long_tail":
    scale = sj.sqrt(sj.div(1, value_at_1) - 1)
    return sj.div(1, (x * scale) ** 2 + 1)

  elif sigmoid == "reciprocal":
    scale = sj.div(1, value_at_1) - 1
    return sj.div(1, sj.abs(x, softness=softness, st_enable=st_enable) * scale + 1)

  elif sigmoid == "cosine":
    scale = sj.div(sj.arccos(2 * value_at_1 - 1), jp.pi)
    scaled_x = x * scale
    with warnings.catch_warnings():
      warnings.filterwarnings(
          action="ignore", message="invalid value encountered in cos"
      )
      cos_pi_scaled_x = jp.cos(jp.pi * scaled_x)
    return sj.where(
        sj.less(
            sj.abs(scaled_x, softness=softness, st_enable=st_enable),
            1, softness=softness, st_enable=st_enable,
        ),
        sj.div(1 + cos_pi_scaled_x, 2),
        0.0,
    )

  elif sigmoid == "linear":
    scale = 1 - value_at_1
    scaled_x = x * scale
    return sj.where(
        sj.less(
            sj.abs(scaled_x, softness=softness, st_enable=st_enable),
            1, softness=softness, st_enable=st_enable,
        ),
        1 - scaled_x,
        0.0,
    )

  elif sigmoid == "quadratic":
    scale = sj.sqrt(1 - value_at_1)
    scaled_x = x * scale
    return sj.where(
        sj.less(
            sj.abs(scaled_x, softness=softness, st_enable=st_enable),
            1, softness=softness, st_enable=st_enable,
        ),
        1 - scaled_x**2,
        0.0,
    )

  elif sigmoid == "tanh_squared":
    scale = jp.arctanh(sj.sqrt(1 - value_at_1))
    return 1 - jp.tanh(x * scale) ** 2

  else:
    raise ValueError(f"Unknown sigmoid type {sigmoid!r}.")


def _compare_to_bound(soft_fn, hard_fn, x, bound, softness, st_enable):
  """``soft_fn(x, bound)``, with an infinite bound compared exactly.

  Against an infinite bound the comparison is constant (``x >= -inf`` always
  holds), so it is not built as a soft comparison: that would pass an infinite
  input to softjax, whose piecewise modes then give NaN gradients.
  """
  if isinstance(bound, numbers.Real):
    if math.isinf(bound):
      return jp.asarray(hard_fn(x, bound), dtype=jp.result_type(x, float))
    return soft_fn(x, bound, softness=softness, st_enable=st_enable)
  finite = ~jp.isinf(bound)
  safe = jp.where(finite, bound, 0.0)
  return jp.where(
      finite,
      soft_fn(x, safe, softness=softness, st_enable=st_enable),
      jp.asarray(hard_fn(x, bound), dtype=jp.result_type(x, float)),
  )


def tolerance(
    x: jp.ndarray,
    bounds: tuple[float, float] = (0.0, 0.0),
    margin: float = 0.0,
    sigmoid: str = "gaussian",
    value_at_margin: float = _DEFAULT_VALUE_AT_MARGIN,
    softness: float = 0.0,
    st_enable: bool = False,
) -> jp.ndarray:
  """Returns 1 when `x` falls inside the bounds, between 0 and 1 otherwise.

  Args:
    x: A jax numpy array.
    bounds: A tuple of floats specifying inclusive `(lower, upper)` bounds for
      the target interval. These can be infinite if the interval is unbounded at
      one or both ends, or they can be equal to one another if the target value
      is exact.
    margin: Float. Parameter that controls how steeply the output decreases as
      `x` moves out-of-bounds. * If `margin == 0` then the output will be 0 for
      all values of `x` outside of `bounds`. * If `margin > 0` then the output
      will decrease sigmoidally with increasing distance from the nearest bound.
    sigmoid: String, choice of sigmoid type. Valid values are: 'gaussian',
      'linear', 'hyperbolic', 'long_tail', 'cosine', 'tanh_squared'.
    value_at_margin: A float between 0 and 1 specifying the output value when
      the distance from `x` to the nearest bound is equal to `margin`. Ignored
      if `margin == 0`.
    softness: Float controlling reward operations and comparisons.
    st_enable: Whether eligible soft operations use straight-through gradients.

  Returns:
    A jax numpy array with values between 0.0 and 1.0.

  Raises:
    ValueError: If `bounds[0] > bounds[1]`.
    ValueError: If `margin` is negative.
  """
  lower, upper = bounds
  if lower > upper:
    raise ValueError("Lower bound must be <= upper bound.")
  if isinstance(margin, numbers.Real) and margin < 0:
    raise ValueError("`margin` must be non-negative.")

  in_bounds = sj.logical_and(
      _compare_to_bound(
          sj.greater_equal, jp.greater_equal, x, lower, softness, st_enable
      ),
      _compare_to_bound(
          sj.less_equal, jp.less_equal, x, upper, softness, st_enable
      ),
  )
  if isinstance(margin, numbers.Real) and margin == 0:
    value = in_bounds
  elif sigmoid == "linear":
    # Linear shoulders as ReLUs of the distance past each bound, floored at 0.
    # Hard mode is identical to the blended form below; with softness each
    # ReLU is smoothed on its own (ungated), so the shoulder stays monotone
    # with a correctly signed slope, instead of an arithmetic blend of the
    # in-bounds and shoulder branches leaking into each other.
    def past(distance, bound):
      # An infinite bound has no shoulder (and would make the ReLU input inf).
      if isinstance(bound, numbers.Real):
        if math.isinf(bound):
          return jp.zeros_like(x)
        return sj.relu(distance, softness=softness, st_enable=st_enable)
      finite = ~jp.isinf(bound)
      safe = jp.where(finite, distance, 0.0)
      return jp.where(
          finite, sj.relu(safe, softness=softness, st_enable=st_enable), 0.0
      )

    over = past(x - upper, upper)
    under = past(lower - x, lower)
    value = sj.relu(
        1.0 - (1.0 - value_at_margin) * sj.div(over + under, margin),
        softness=softness,
        st_enable=st_enable,
    )
    if not isinstance(margin, numbers.Real):
      value = sj.where(margin == 0, in_bounds, value)
  else:
    # ``sj.where`` is an arithmetic blend, so avoid constructing an unused
    # infinite branch (which would otherwise produce ``0 * inf = NaN``).
    safe_lower = jp.where(jp.isinf(lower), x, lower)
    safe_upper = jp.where(jp.isinf(upper), x, upper)
    d = sj.div(
        sj.where(
            _compare_to_bound(sj.less, jp.less, x, lower, softness, st_enable),
            safe_lower - x,
            x - safe_upper,
        ),
        margin,
    )
    value = sj.where(
        in_bounds,
        1.0,
        _sigmoids(d, value_at_margin, sigmoid, softness, st_enable),
    )
    if not isinstance(margin, numbers.Real):
      value = sj.where(margin == 0, in_bounds, value)

  return value
