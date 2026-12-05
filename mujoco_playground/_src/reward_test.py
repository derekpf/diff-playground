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
"""Tests for smooth reward primitives."""

import jax
import jax.numpy as jp
import numpy as np
from absl.testing import absltest, parameterized

from mujoco_playground._src import reward
from mujoco_playground._src import softjax as sj

_SIGMOIDS = (
    "gaussian",
    "hyperbolic",
    "long_tail",
    "reciprocal",
    "cosine",
    "linear",
    "quadratic",
    "tanh_squared",
)


class RewardTest(parameterized.TestCase):

  def test_tolerance_uses_reward_softness_for_comparisons(self):
    x = jp.array(-0.01)
    hard = reward.tolerance(
        x, bounds=(0.0, 1.0), softness=0.0
    )
    soft = reward.tolerance(
        x, bounds=(0.0, 1.0), softness=0.1
    )
    self.assertEqual(float(hard), 0.0)
    self.assertGreater(float(soft), 0.0)

  def test_tolerance_st_mode_has_hard_value_and_soft_gradient(self):
    fn = lambda x: reward.tolerance(
        x,
        bounds=(0.0, 1.0),
        softness=0.1,
        st_enable=True,
    )
    self.assertEqual(float(fn(-0.01)), 0.0)
    self.assertGreater(float(jax.grad(fn)(-0.01)), 0.0)


  @parameterized.parameters(
      ((-0.2, 0.2), 0.0, (-0.2, 0.2)),
      ((-0.2, 0.2), 0.5, (-0.2, 0.2)),
      ((0.0, 0.0), 0.0, (0.0,)),
      ((0.0, 0.0), 0.5, (0.0,)),
  )
  def test_tolerance_is_finite_at_inclusive_boundaries(
      self, bounds, margin, boundary_values
  ):
    for softness in (0.1, 0.05, 0.01, 0.005, 0.001):
      values = reward.tolerance(
          jp.array(boundary_values),
          bounds=bounds,
          margin=margin,
          softness=softness,
      )
      self.assertTrue(np.all(np.isfinite(values)))
      self.assertTrue(np.all(np.asarray(values) >= 0.0))
      self.assertTrue(np.all(np.asarray(values) <= 1.0))

  @parameterized.parameters(0.0, 0.5)
  def test_tolerance_is_finite_and_differentiable(self, margin):
    def objective(x):
      return reward.tolerance(
          x,
          bounds=(-0.2, 0.2),
          margin=margin,
          sigmoid="gaussian",
          softness=0.01,
      ).sum()

    values, gradients = jax.jit(jax.value_and_grad(objective))(
        jp.array([-1.0, -0.2, 0.0, 0.2, 1.0])
    )
    self.assertTrue(np.all(np.isfinite(values)))
    self.assertTrue(np.all(np.isfinite(gradients)))
    self.assertGreater(np.linalg.norm(np.asarray(gradients)), 0.0)

  def test_tolerance_with_infinite_bounds_is_finite(self):
    values = reward.tolerance(
        jp.array([-1.0, 0.0, 1.0]), bounds=(2.5, float("inf")), margin=1.25
    )
    self.assertTrue(np.all(np.isfinite(values)))

  @parameterized.product(
      mode=("smooth", "c0", "c1", "c2"),
      sigmoid=("gaussian", "linear"),
      bounds=((2.5, float("inf")), (-float("inf"), 0.5)),
      array_margin=(False, True),
  )
  def test_tolerance_with_infinite_bounds_has_finite_gradients(
      self, mode, sigmoid, bounds, array_margin
  ):
    # An infinite bound used to reach softjax as an infinite comparison input,
    # where the piecewise modes' unused polynomial branch makes NaN gradients.
    # An array margin makes the linear sigmoid use the in-bounds comparison too.
    margin = jp.array(1.25) if array_margin else 1.25

    def fn(x):
      with sj.default_mode(mode):
        return reward.tolerance(
            x, bounds=bounds, margin=margin, sigmoid=sigmoid,
            softness=0.1, st_enable=True,
        ).sum()

    x = jp.array([-1.0, 0.0, 1.0, 3.0])
    hard = reward.tolerance(x, bounds=bounds, margin=margin, sigmoid=sigmoid)
    with sj.default_mode(mode):
      values = reward.tolerance(
          x, bounds=bounds, margin=margin, sigmoid=sigmoid,
          softness=0.1, st_enable=True,
      )
    np.testing.assert_allclose(values, hard, rtol=1e-6, atol=1e-6)
    self.assertTrue(np.all(np.isfinite(jax.grad(fn)(x))))

  @parameterized.parameters(*_SIGMOIDS)
  def test_sigmoids_are_finite_and_differentiable(self, sigmoid):
    def objective(x):
      return reward.tolerance(
          x,
          bounds=(-0.2, 0.2),
          margin=0.5,
          sigmoid=sigmoid,
          softness=0.01,
      ).sum()

    values, gradients = jax.jit(jax.value_and_grad(objective))(
        jp.array([-1.5, -0.2, 0.0, 0.2, 1.5])
    )
    self.assertTrue(np.all(np.isfinite(values)))
    self.assertTrue(np.all(np.isfinite(gradients)))
    self.assertGreater(np.linalg.norm(np.asarray(gradients)), 0.0)

  @parameterized.parameters(*_SIGMOIDS)
  def test_sigmoids_have_finite_boundary_gradients(self, sigmoid):
    def objective(x):
      return reward.tolerance(
          x,
          bounds=(0.0, 0.0),
          margin=0.5,
          sigmoid=sigmoid,
          softness=0.01,
      ).sum()

    value, gradient = jax.jit(jax.value_and_grad(objective))(jp.array([0.0]))
    self.assertTrue(np.all(np.isfinite(value)))
    self.assertTrue(np.all(np.isfinite(gradient)))

  def test_soft_primitives_are_finite_at_boundaries(self):
    def objective(x):
      softness = 0.01
      vector = jp.stack([x, jp.zeros_like(x)])
      comparisons = sj.logical_and(
          sj.greater_equal(x, -0.2, softness=softness),
          sj.less_equal(x, 0.2, softness=softness),
      )
      gates = sj.logical_or(
          sj.any(sj.greater(vector, 0.0, softness=softness), axis=0),
          sj.all(sj.less(vector, 2.0, softness=softness), axis=0),
      )
      return (
          sj.abs(x, softness=softness)
          + sj.sqrt(x)
          + sj.log(x)
          + sj.norm(vector, axis=0)
          + sj.div(x, sj.norm(vector, axis=0))
          + sj.clip(x, -0.5, 0.5, softness=softness, gated=False)
          + sj.min(
              jp.stack([x, 0.25 * jp.ones_like(x)]),
              axis=0,
              softness=softness,
          )
          + sj.max(
              jp.stack([x, -0.25 * jp.ones_like(x)]),
              axis=0,
              softness=softness,
          )
          + sj.where(comparisons, x, -x)
          + gates
          + sj.arcsin(sj.clip(x, -1.0, 1.0, softness=softness, gated=False))
          + sj.arccos(sj.clip(x, -1.0, 1.0, softness=softness, gated=False))
      ).sum()

    values, gradients = jax.jit(jax.value_and_grad(objective))(
        jp.array([-2.0, -0.5, 0.0, 0.5, 2.0])
    )
    self.assertTrue(np.all(np.isfinite(values)))
    self.assertTrue(np.all(np.isfinite(gradients)))
    self.assertGreater(np.linalg.norm(np.asarray(gradients)), 0.0)


if __name__ == "__main__":
  absltest.main()
