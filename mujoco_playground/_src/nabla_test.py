"""Tests for the locomotion and manipulation environments on impl="nabla".

test_env runs each environment and its gradient; test_physics judges the engine
in the states that it visits, by exact geometry and by MuJoCo C. test_saltation
judges the shortcuts of the contacts' timing terms there: that the terms are
right is what NablaEngine's scripts/forest/saltation_check.py tests.

JAX keeps some memory of all that it compiles, about 1 GB per test: run them in
parts. With TEST_TOTAL_SHARDS=8 a run takes the part TEST_SHARD_INDEX (0 to 7).
"""

from concurrent import futures
import functools
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jp
import mujoco
from mujoco import mjx
import mujoco.mjx.nabla as mjxn
from mujoco_playground._src import locomotion
from mujoco_playground._src import manipulation
from mujoco_playground._src import mjx_env
from mujoco_playground._src import registry
from mujoco_playground._src import wrapper
import numpy as np

if mjxn.NABLA_INSTALLED:
  from mujoco.mjx.nabla import forward as nabla_forward
  from mujoco.mjx.nabla import test_util
  from nablaengine import jax_ffi
  from nablaengine import soft_adjoint
  from nablaengine.forest_engine import saltation

_ENVS = locomotion.ALL_ENVS + manipulation.ALL_ENVS


_BOX = mujoco.mjtGeom.mjGEOM_BOX
_CONTACT_SENSOR = mujoco.mjtSensor.mjSENS_CONTACT
_FOUND = 1 << int(mujoco.mjtConDataField.mjCONDATA_FOUND)
# Boxes meet through MuJoCo's convex search and clipping: faces within 5 degrees
# count as parallel, and 32 bits miss a few of the shallowest contacts.
_BOX_LIMITS = {
    "missing": 3e-4, "dist": 2e-3, "normal": 5e-3, "point": 2e-3, "extra": 0.5
}
_PRECONTACT_SOLIMP = (0.9, 0.95, 0.02, 0.5, 2.0)
_SOFTNESS = ("stickslip", "liftoff", "limit", "frictionloss")


def _states(env, worlds=16, steps=(0, 8, 40)):
  """Data of all worlds after these control steps, half of random actions (the
  robots fall), half of none (they stand on, and hold, what they touch); with
  random wrenches of a part of its weight on every body."""
  keys = jax.random.split(jax.random.PRNGKey(0), worlds)
  state = jax.jit(jax.vmap(env.reset))(keys)
  step = jax.jit(jax.vmap(env.step))
  fields = ("qpos", "qvel", "ctrl", "mocap_pos", "mocap_quat")
  kept, random = [], jp.arange(worlds)[:, None] % 2
  for i in range(max(steps) + 1):
    if i in steps:
      kept.append({f: getattr(state.data, f) for f in fields})
    key = jax.random.PRNGKey(i)
    action = jax.random.uniform(key, (worlds, env.action_size), minval=-1)
    state = step(state, random * action)
  kept = {f: jp.concatenate([k[f] for k in kept]) for f in fields}
  size = env.mj_model.body_mass[:, None] * [3, 3, 3, 0.15, 0.15, 0.15]
  kept["xfrc_applied"] = size * jax.random.normal(
      jax.random.PRNGKey(0), (len(kept["qpos"]), *size.shape)
  )
  data = mjx.make_data(env.mj_model, impl="nabla")
  return jax.vmap(lambda x: data.replace(**x))(kept)


@absltest.skipIf(
    not mjxn.NABLA_INSTALLED or jax.devices()[0].platform != "gpu",
    "needs nablaengine and a CUDA GPU",
)
class NablaTest(parameterized.TestCase):

  @parameterized.named_parameters((name, name) for name in _ENVS)
  def test_env(self, env_name: str) -> None:
    """Batched reset and steps, and the gradient through them, of the reward and
    (as a reward clipped at 0 has none) the velocities."""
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
      return s.reward.sum() + s.data.qvel.sum(), s

    grad, final = jax.jit(jax.grad(rollout, has_aux=True))(actions)
    obs_shape = jax.tree_util.tree_map(lambda x: x.shape[1:], final.obs)
    obs_shape = obs_shape[0] if isinstance(obs_shape, tuple) else obs_shape
    self.assertEqual(obs_shape, env.observation_size)
    for x in (final.data.qpos, final.reward, grad, *jax.tree.leaves(final.obs)):
      self.assertTrue(jp.isfinite(x).all())
    self.assertTrue((jp.abs(grad).max(axis=(0, 2)) > 0).all())  # each world

  def test_training(self) -> None:
    """The training wrappers in a scan, of which the softened options and the
    timing terms change only the gradient; a control step's substeps are C's."""
    env = registry.load(
        "Go1JoystickFlatTerrain", config_overrides={"impl": "nabla"}
    )
    model, m = env.mjx_model, env.mj_model
    keys = jax.random.split(jax.random.PRNGKey(0), 8)
    actions = 0.3 * jax.random.normal(
        jax.random.PRNGKey(1), (4, 8, env.action_size)
    )
    softened = model.opt.replace(
        **{f"{name}_softness": 0.05 for name in _SOFTNESS},
        precontact_solimp=jp.array(_PRECONTACT_SOLIMP),
        collision_grad_clip_wrt_med=5.0,
    )
    timed = softened.replace(saltation_eps=1e-2)
    qpos, grads = [], []
    for opt in (model.opt, softened, timed):
      env._mjx_model = model.replace(opt=opt)  # pylint: disable=protected-access
      wrapped = wrapper.wrap_for_brax_training(env, episode_length=3)
      state = jax.jit(wrapped.reset)(keys)

      def loss(actions, state, wrapped=wrapped):
        def step(s, a):
          s = wrapped.step(s, a)
          return s, (s.reward, s.data.qpos)

        _, (reward, qpos) = jax.lax.scan(step, state, actions)
        return reward.sum(), qpos

      grad, q = jax.jit(jax.grad(loss, has_aux=True))(actions, state)
      self.assertTrue(jp.isfinite(grad).all())
      qpos.append(q)
      grads.append(grad)
    for i in (1, 2):
      np.testing.assert_array_equal(qpos[i], qpos[0])
      self.assertGreater(jp.abs(grads[i] - grads[i - 1]).max(), 0)

    d = mujoco.MjData(m)
    data = jax.tree.map(lambda x: x[0], state.data)
    d.qpos[:], d.qvel[:], d.ctrl[:] = data.qpos, data.qvel, data.qpos[7:] + 0.05
    data = jax.jit(mjx_env.step, static_argnums=3)(
        model, data, jp.array(d.ctrl), env.n_substeps
    )
    for _ in range(env.n_substeps):
      mujoco.mj_step(m, d)
    np.testing.assert_allclose(data.qpos, d.qpos, atol=1e-5)
    np.testing.assert_allclose(data.qvel, d.qvel, atol=2e-3)

  def _check_contacts(self, ref, dx, rows, width=0.0):
    """Contacts, or precontact rows, are at the exact distance of the geoms."""

    def judge(w):
      d = ref.engine_data(dx, w)
      errors = ref.judge(d, rows[w], width)
      if not width:
        errors += ref.judge_heightfields(d, rows[w])
      return errors

    worlds = self._map(judge, len(rows))
    missing = ["missing" in e for errors in worlds for _, e in errors]
    self.assertLessEqual(sum(missing), 0.02 * len(missing))
    for w, errors in enumerate(worlds):
      for geoms, e in errors:
        boxes = all(g < 0 or ref.me.geom_type[g] == _BOX for g in geoms)
        for name, x in e.items():
          limit = _BOX_LIMITS[name] if boxes else 5e-5
          if width and name == "normal":  # (the search ends within a degree)
            limit = max(limit, 5e-4)
          self.assertLess(x, limit, f"{w} {geoms} {name}")

  def _map(self, fn, n):
    with futures.ThreadPoolExecutor(8) as pool:
      return list(pool.map(fn, range(n)))

  @parameterized.named_parameters((name, name) for name in _ENVS)
  def test_physics(self, env_name: str) -> None:
    """Contacts, precontact rows, one step, its sensors and their gradients."""
    env = registry.load(env_name, config_overrides={"impl": "nabla"})
    ref = test_util.ModelReference(env.mj_model, env.mjx_model)
    dx = _states(env)
    n = len(dx.qpos)
    self.assertTrue(jp.isfinite(dx.qpos).all() and jp.isfinite(dx.qvel).all())
    new, rows, tape = ref.forward(*ref.inputs(dx))
    self._check_contacts(ref, dx, rows)
    # (in the order of the pairs, not of the lanes that found them, which can
    # change from run to run and with it the rounding)
    for r in rows:
      np.testing.assert_array_equal(r.pair, np.sort(r.pair))
    if ref.build["terrain"] is None:  # (it takes no precontact rows)
      pre = ref.precontact(tape, ref.inputs(dx)[-1], _PRECONTACT_SOLIMP)
      self._check_contacts(ref, dx, pre, width=_PRECONTACT_SOLIMP[2])

    # the step is C's from the engine's own contacts
    step = lambda w: ref.step_with(ref.engine_data(dx, w), rows[w])
    want = np.array(self._map(step, n))
    scale = np.abs(want - dx.qvel).max(axis=1, keepdims=True) + 0.2
    self.assertLess((np.abs(new - want) / scale).max(), 1e-3)

    # where that is also C's step from its own contacts (its box-box routine can
    # place them some um apart, and their derivatives a few percent), none only
    # by rounding, the sensors and the gradients are those of the latter
    def c_step(w):
      d = ref.model_data(dx, w)
      mujoco.mj_step(ref.m, d)
      at_margin = np.abs(d.contact.dist - d.contact.includemargin) < 1e-6
      error = np.abs(want[w] - d.qvel) / scale[w]
      return error.max() < 2e-5 and not at_margin.any(), d.sensordata

    same, sensors = zip(*self._map(c_step, n))
    same, sensors = np.flatnonzero(same), np.array(sensors)
    self.assertGreater(len(same), 8)
    one_step = functools.partial(nabla_forward.step, ref.mx)
    got = np.array(jax.jit(jax.vmap(one_step))(dx).sensordata)
    # (how many points a touching face has differs: C lists at most four)
    found = ref.m.sensor_type == _CONTACT_SENSOR
    found &= ref.m.sensor_intprm[:, 0] == _FOUND
    found = np.repeat(found, ref.m.sensor_dim)
    got[:, found], sensors[:, found] = got[:, found] > 0, sensors[:, found] > 0
    size = np.maximum(np.abs(sensors).max(axis=0, initial=1), 1)
    error = np.abs(got - sensors)[same] / size
    self.assertLess(error.max(initial=0), 5e-3)

    rng = np.random.default_rng(0)
    wq, wv = rng.normal(size=ref.m.nq), rng.normal(size=ref.m.nv)
    ws = rng.normal(size=ref.m.nsensordata) / size * ~found
    same = same[:: max(1, len(same) // 16)]
    for weights in ((wq, wv, 0 * ws), (0 * wq, 0 * wv, ws)):
      if not np.any(np.concatenate(weights)):
        continue
      grad = ref.vjp(dx, *(jp.asarray(x, jp.float32) for x in weights))
      errors = lambda i: test_util.gradient_errors(
          ref.m, ref.model_data(dx, same[i]), *weights[:2], grad[same[i]],  # pylint: disable=cell-var-from-loop
          weights[2],  # pylint: disable=cell-var-from-loop
      )
      error, spread = np.moveaxis(self._map(errors, len(same)), 1, 0)
      judged = spread < 1e-3
      self.assertGreater(judged.mean(), 0.8)
      self.assertLess(np.where(judged, error, 0).max(), 1e-2)

  @parameterized.parameters(
      "Go1JoystickFlatTerrain",
      "G1JoystickFlatTerrain",  # (more than 32 dofs)
      "LeapCubeReorient",  # (boxes)
      "AlohaHandOver",  # (equality rows: full solves only)
      "Go1JoystickRoughTerrain",  # (heightfields)
      "G1JoystickRoughTerrain",
  )
  def test_saltation(self, env_name: str) -> None:
    """The timing terms over a control step: their small systems give what full
    solves do, and a large saltation_eps leaves the gradient without them, also
    with the faces that the backward passes hand on, softened and precontact
    rows."""
    env = registry.load(env_name, config_overrides={"impl": "nabla"})
    ref = test_util.ModelReference(env.mj_model, env.mjx_model)
    qpos, qvel, ctrl, com = (
        jp.asarray(x, jp.float32) for x in ref.inputs(_states(env, worlds=64))
    )
    one = jp.ones(len(qpos))
    ref.select()
    tape = jax_ffi.forward(
        qpos, qvel, jp.zeros_like(qvel), ctrl, one, com,
        iterations=test_util.ITERATIONS, substeps=env.n_substeps, tape=True,
    )[4]
    rng = np.random.default_rng(0)
    wq, wv = (
        jp.asarray(rng.normal(size=x.shape), jp.float32) for x in (qpos, qvel)
    )

    @functools.lru_cache
    def adjoint(rows=saltation.SMALL_ROWS, **options):
      with mock.patch.object(saltation, "SMALL_ROWS", rows):
        return soft_adjoint.SoftAdjoint(
            ref.model, **options, **ref.build, **ref.cull
        )

    def gradient(eps, solimp=None, softness=0.0, **options):
      soft = soft_adjoint.softening(
          **dict.fromkeys(_SOFTNESS, softness), precontact_solimp=solimp
      )
      timed = {}
      if eps:
        timed = dict(
            ctrl=ctrl, iterations=test_util.ITERATIONS, saltation_eps=eps
        )
      adj = adjoint(saltation=eps > 0, precontact=solimp is not None, **options)
      grad = adj.backward(
          tape, one, com, wq, wv, soft, substeps=env.n_substeps,
          soft_grad=False, contact_stop_grad=True, **timed,
      )
      grad = np.concatenate([np.asarray(x, float) for x in grad[:3]], axis=1)
      self.assertTrue(np.isfinite(grad).all())
      return grad

    def error(got, want):
      size = np.linalg.norm(want, axis=1)
      return np.linalg.norm(got - want, axis=1) / size

    hard, timed = gradient(0), gradient(1e-2)
    self.assertGreater((error(timed, hard) > 0.1).mean(), 0.1)
    self.assertLess(error(timed, gradient(1e-2, rows=0)).max(), 1e-2)
    self.assertLess(error(gradient(1e20), hard).max(), 1e-3)
    if ref.build["terrain"] is not None:  # (it takes no precontact rows)
      return
    # (rows up to 0 m apart: none, but the pass that finds them runs)
    soft = gradient(0, softness=0.02)
    no_rows = np.float32([0, 0.02, 0, 0.1, 10])
    got = gradient(1e20, no_rows, softness=0.02)
    self.assertLess(error(got, soft).max(), 1e-3)
    wide = np.float32([0, 0.02, 1, 0.1, 10])
    got = gradient(1e-2, wide, softness=0.02)
    want = gradient(1e-2, wide, softness=0.02, rows=0)
    self.assertLess(error(got, want).max(), 1e-2)


if __name__ == "__main__":
  absltest.main()
