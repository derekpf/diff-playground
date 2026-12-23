"""Tests for the locomotion and manipulation environments on impl="nabla"."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jp
from mujoco import mjx
import mujoco.mjx.nabla as mjxn
from mujoco_playground._src import locomotion
from mujoco_playground._src import manipulation
from mujoco_playground._src import registry

_ENVS = locomotion.ALL_ENVS + manipulation.ALL_ENVS


@absltest.skipIf(
    not mjxn.NABLA_INSTALLED or jax.devices()[0].platform != "gpu",
    "needs nablaengine and a CUDA GPU",
)
class NablaTest(parameterized.TestCase):

  @parameterized.named_parameters((name, name) for name in _ENVS)
  def test_env(self, env_name: str) -> None:
    """Batched reset and steps, and the reward's gradient through them."""
    env = registry.load(env_name, config_overrides={"impl": "nabla"})
    self.assertEqual(env.mjx_model.impl, mjx.Impl.NABLA)
    keys = jax.random.split(jax.random.PRNGKey(0), 4)
    state = jax.jit(jax.vmap(env.reset))(keys)
    actions = 0.3 * jax.random.normal(
        jax.random.PRNGKey(1), (2, 4, env.action_size)
    )

    def rollout(actions):
      s = state
      for a in actions:
        s = jax.vmap(env.step)(s, a)
      return s.reward.sum(), s

    grad, final = jax.jit(jax.grad(rollout, has_aux=True))(actions)
    obs_shape = jax.tree_util.tree_map(lambda x: x.shape[1:], final.obs)
    obs_shape = obs_shape[0] if isinstance(obs_shape, tuple) else obs_shape
    self.assertEqual(obs_shape, env.observation_size)
    for x in (final.data.qpos, final.reward, grad, *jax.tree.leaves(final.obs)):
      self.assertTrue(jp.isfinite(x).all())


if __name__ == "__main__":
  absltest.main()
