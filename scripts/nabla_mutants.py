"""Checks that the Nabla tests catch errors: puts known ones back, one by one.

Each mutant is a copy of the NablaEngine and MJX sources with one change: an
error that was once found and fixed, or a plausible slip in the physics. The
tests named with it must fail on the copy; the sources stay as they are. A
mutant that the tests pass is an error they would miss.

  python scripts/nabla_mutants.py [--jobs 2] [--out DIR] [NAME ...]
"""

import argparse
import concurrent.futures
import dataclasses
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time

import mujoco

ROOT = pathlib.Path(__file__).resolve().parents[1]
ENGINE = ROOT / "extern/NablaEngine_st/src/nablaengine"
SCRIPTS = ROOT / "extern/NablaEngine_st/scripts"
MJX = ROOT / "extern/diff-mjx/mjx/mujoco/mjx"


@dataclasses.dataclass(frozen=True)
class Mutant:
  """One change of the sources, and the tests that must notice it.

  Attributes:
    file: the source it changes, under nablaengine/ or mjx/
    old: the text to replace, all its occurrences
    new: its replacement
    tests: arguments of the test run: a test file under mjx/nabla or the
      playground's, then the names of its tests; or a check under
      NablaEngine's scripts, then its arguments
    past: whether it was once in the sources (else it is made up)
  """

  file: str
  old: str
  new: str
  tests: tuple[str, ...]
  past: bool = True


_ENGINE = "nablaengine/"
_FORWARD = "nablaengine/g1_engine/step.py"
_CONTACT_VJP = "nablaengine/g1_engine/adjoint_contact.py"
_BRIDGE = "mjx/nabla/"
_SENSOR = "mjx/_src/sensor.py"


def _task(name: str) -> tuple[str, ...]:
  return ("nabla_test.py", f"NablaTest.test_physics_{name}")


def _bridge(*names: str) -> tuple[str, ...]:
  return ("forward_test.py", *(f"NablaTest.test_{n}" for n in names))


def _saltation(part: str) -> tuple[str, ...]:
  return ("forest/saltation_check.py", part)


MUTANTS: dict[str, Mutant] = {
    # Errors that were in the sources.
    "library-of-another-model": Mutant(
        _ENGINE + "jax_ffi.py",
        "ident = json.dumps([text, chash,",
        "ident = json.dumps([chash,",
        _bridge("engine_options"),
    ),
    "parallel-capsules": Mutant(
        _ENGINE + "forest_engine/step.py",
        """  if (capcap_parallel(c)) { *x1 = e ? -1.f : 1.f; *f1 = false; }
  else {
    float t[3];
    cross_rn(c.a2, c.dif, t);
    *f1 = capcap_clamp(dot3_rn(t, c.w) / c.det, x1);
  }
  *f2 = capcap_clamp(RFMA(-c.mb, *x1, c.v) / c.mc, x2);
""",
        """  const float det = RFMA(c.ma, c.mc, -RMUL(c.mb, c.mb));
  *f1 = capcap_clamp(RFMA(c.mc, c.u, -RMUL(c.mb, c.v)) / det, x1);
  *f2 = capcap_clamp(RFMA(c.ma, c.v, -RMUL(c.mb, c.u)) / det, x2);
""",
        ("contact_test.py", "RoundTest"),
    ),
    "deep-capsule-on-terrain-edge": Mutant(
        _FORWARD,
        "    if (dot3_rn(be, be) > 0.f) {\n",
        "    type = HF_DEEP;\n    if (false) {\n",
        ("contact_test.py", "HeightfieldTest"),
    ),
    "box-contact-beside-the-box": Mutant(
        _FORWARD,
        "if (!hf_box_touches(P, F, A, sz, n, best, q, support)) {",
        "if (false) {",
        ("contact_test.py", "HeightfieldTest"),
    ),
    "terrain-floor-of-another-element": Mutant(
        _FORWARD,
        "if (e != c_telem[t]) continue;",
        "",
        _bridge("heightfield_models"),
    ),
    "terrain-edge-gradient-held": Mutant(
        _CONTACT_VJP,
        "bool edge = con.type >= HF_EDGE,",
        "bool edge = false,",
        _bridge("heightfield_grad"),
    ),
    "bodies-after-the-32nd": Mutant(
        _ENGINE + "forest_engine/dist_device.py",
        "for (int b = lane; b < NB; b += 32) {",
        "for (int b = lane; b < NB; b += NB) {",
        _bridge("many_bodies"),
    ),
    "mesh-in-softened-adjoint": Mutant(
        _ENGINE + "forest_engine/soft_adjoint.py",
        '"&mvid" in call',
        "False",
        _bridge("zero_softness"),
    ),
    "linkage-weights": Mutant(
        _ENGINE + "envs/convert.py",
        'if invweight == "geom" and _connect_invweights(m0, m, spec):',
        "if False:",
        _task("PandaRobotiqPushCube"),
    ),
    "batched-model-ignored": Mutant(
        _BRIDGE + "forward.py",
        "if any(jax.tree.leaves(in_batched[1])):",
        "if False:",
        _bridge("refuses_batched_model"),
    ),
    "lost-model-change": Mutant(
        _BRIDGE + "io.py",
        "('contype', 'conaffinity', 'condim', 'priority')",
        "('condim', 'priority')",
        _bridge("changed_model"),
    ),
    "contacts-in-order-of-arrival": Mutant(
        _ENGINE + "forest_engine/step.py",
        "#if !HAS_TERRAIN  // (a terrain build sorts",
        "#if HAS_DEFER  // (a terrain build sorts",
        _task("Go1Getup"),
    ),
    "moved-spring-length": Mutant(
        _BRIDGE + "io.py",
        "st.springlength = m.tendon_lengthspring[st.id]",
        "pass",
        _bridge("changed_model"),
        past=False,
    ),
    "lost-mesh-change": Mutant(
        _ENGINE + "model/fields.py",
        'for p in ("mesh_vert", "mesh_graph", "mesh_poly")',
        "for p in ()",
        _bridge("changed_model"),
    ),
    "contact-dimension-ignored": Mutant(
        "mjx/_src/support.py",
        "force = jp.where(d._impl.contact.dim[:, None] == dim, force, 0)",
        "pass",
        _bridge("model_forms"),
    ),
    "mocap-tendon-at-the-origin": Mutant(
        _BRIDGE + "io.py",
        "any(_mocap_id(m, b) >= 0 for b in bodies)",
        "not bodies",
        _bridge("mocap_forms"),
    ),
    "mocap-side-site-at-the-origin": Mutant(
        _BRIDGE + "io.py",
        "*side[side >= 0].astype(int)]",
        "]",
        _bridge("mocap_forms"),
    ),
    "terrain-element-in-softened-adjoint": Mutant(
        _ENGINE + "forest_engine/soft_adjoint.py",
        '.replace("@PAIR@", adjoint.contact_pair_lines(unit))',
        '.replace("@PAIR@", "const int pair = e & 0xFFFFu, slot = e >> 16;")',
        _bridge("two_heightfields_gradient_options"),
    ),
    "torque-of-condim-4-unknown": Mutant(
        _BRIDGE + "forward.py",
        "table.get('torsion', jp.zeros_like(dist))",
        "jp.where(contact.dim > 3, jp.nan, 0)",
        _bridge("condim4_bodies"),
    ),
    "wrench-ids-of-64-bits": Mutant(
        _BRIDGE + "io.py",
        "np.array(sorted(wrenches), np.int32)",
        "np.array(sorted(wrenches), int)",
        _bridge("scan_x64"),
    ),
    "geom-ids-of-64-bits": Mutant(
        _BRIDGE + "io.py",
        "slots(contact.geom, -1).astype(jp.int32)",
        "slots(contact.geom, -1)",
        _bridge("scan_x64"),
    ),
    "contact-sensors-at-no-stage": Mutant(
        _SENSOR,
        "  stage_acc |= m.sensor_type == SensorType.CONTACT\n",
        "",
        _task("Go1JoystickFlatTerrain"),
    ),
    "contact-sensor-sign": Mutant(
        _SENSOR,
        """          else:  # geom1; geom1, geom2
            is_flip = (geomid1[cid] == np.repeat(sensorid1, num))[:, None]
""",
        """          elif reftype == ObjType.UNKNOWN:
            is_flip = (geomid1[cid] == np.repeat(sensorid1, num))[:, None]
          else:
            is_flip = np.repeat(sensorid1 > sensorid2, num)[:, None]
""",
        _bridge("contact_sensors"),
    ),
    "side-of-a-face-from-the-events-search": Mutant(
        _ENGINE + "forest_engine/soft_adjoint.py",
        "rec.c[k] = t[2 + k];",
        "rec.c[k] = 0.f;",
        _saltation("shortcuts"),
    ),
    "timing-on-another-heightfield": Mutant(
        _ENGINE + "forest_engine/saltation.py",
        "return (int)(e >> 16 | ((__float_as_uint(rec[OFF_TELEM + (c >> 1)])"
        " >> 16 * (c & 1)) & 0xFFFFu) << 8);",
        "return (int)(e >> 16);",
        _saltation("terrain"),
    ),
    "contacts-lost-on-large-boxes": Mutant(
        _ENGINE + "ccd.py",
        "(xnorm < 1e-4f || xnorm * xnorm < 1e-6f * reach2)",
        "xnorm < 1e-4f",
        ("collision/found_check.py",),
    ),
    # Made up: a term dropped, a sign, a bound.
    "damping-gradient-dropped": Mutant(
        _ENGINE + "forest_engine/adjoint.py",
        "    s.Pv[i] += c_damp[i] * s.lam[i];\n",
        "",
        _task("Go1Getup"),
        past=False,
    ),
    "limit-impedance-gradient-dropped": Mutant(
        _ENGINE + "forest_engine/adjoint_contact.py",
        "*Pphi = lam * (dD * x + D * (k * (imp + dimp * pos)));",
        "*Pphi = lam * (D * (k * (imp + dimp * pos)));",
        _bridge("many_bodies"),
        past=False,
    ),
    "terrain-capsule-point-held": Mutant(
        _CONTACT_VJP,
        "slides = gt == 2 && con.t > 0.f && con.t < 1.f;",
        "slides = false;",
        _bridge("heightfield_grad"),
        past=False,
    ),
    "contact-dimension-always-3": Mutant(
        _BRIDGE + "io.py",
        "      dim=_row(me.pair_dim[pairs]),\n",
        "      dim=_row(0 * me.pair_dim[pairs] + 3),\n",
        _bridge("model_forms"),
    ),
    "make-data-inside-jit": Mutant(
        _BRIDGE + "io.py",
        "jp.asarray(x)[order]",
        "x[order]",
        _bridge("make_data"),
    ),
    "one-contact-of-parallel-capsules": Mutant(
        _ENGINE + "forest_engine/step.py",
        "const int ends = capcap_parallel(cc) ? 2 : 1;",
        "const int ends = 1;",
        ("contact_test.py", "RoundTest.test_contacts"),
        past=False,
    ),
    "contact-curvature-dropped": Mutant(
        _ENGINE + "forest_engine/adjoint_contact.py",
        "vb[k] = n[k] * dt + kap * (nt[k] - n[k] * nn);",
        "vb[k] = n[k] * dt;",
        ("contact_test.py", "RoundTest"),
        past=False,
    ),
    "friction-gradient-1-percent": Mutant(
        _ENGINE + "forest_engine/adjoint.py",
        "const float mu = PFOOT(pair) ? s.fric : PMU(pair);",
        "const float mu = 1.01f * (PFOOT(pair) ? s.fric : PMU(pair));",
        _task("Go1JoystickFlatTerrain"),
        past=False,
    ),
    "capsule-parameter-sign": Mutant(
        _ENGINE + "forest_engine/step.py",
        "*f2 = capcap_clamp(RFMA(-c.mb, *x1, c.v) / c.mc, x2);",
        "*f2 = capcap_clamp(RFMA(c.mb, *x1, c.v) / c.mc, x2);",
        _task("G1JoystickFlatTerrain"),
        past=False,
    ),
    "precontact-half-width": Mutant(
        _ENGINE + "forest_engine/precontact.py",
        "(all || s.pos[c] >= -width)",
        "(all || s.pos[c] >= -0.5f * width)",
        ("contact_test.py", "RoundTest"),
        past=False,
    ),
    "convex-contacts-1-mm-late": Mutant(
        _ENGINE + "forest_engine/step.py",
        "for (int i = 0; i < o.n; i++) add_contact(",
        "for (int i = 0; i < o.n; i++) if (o.dist[i] < -1e-3f) add_contact(",
        _task("LeapCubeReorient"),
        past=False,
    ),
    "mocap-orientation-ignored": Mutant(
        _BRIDGE + "forward.py",
        "pose = jp.concatenate([d.mocap_pos[ids], d.mocap_quat[ids]], axis=1)",
        "pose = jp.concatenate("
        "[d.mocap_pos[ids], jp.eye(4)[:1].repeat(len(ids), 0)], axis=1)",
        _bridge("mocap_contacts"),
        past=False,
    ),
    "quaternion-length-ignored": Mutant(
        _BRIDGE + "forward.py",
        "qpos = _unit_quats(m, d.qpos)",
        "qpos = d.qpos",
        _bridge("contact_sensors"),
    ),
    "contact-force-gradient-dropped": Mutant(
        _BRIDGE + "forward.py",
        "if not eng.info['contact_grad']:",
        "if True:",
        _bridge("contact_sensors"),
        past=False,
    ),
    "contact-geoms-swapped": Mutant(
        _BRIDGE + "io.py",
        "np.argsort(me.geom_type[geom], axis=1, kind='stable')",
        "np.argsort(-me.geom_type[geom], axis=1, kind='stable')",
        _bridge("contact_sensors"),
        past=False,
    ),
    "library-of-another-thread": Mutant(
        _BRIDGE + "io.py",
        "_LOCK = threading.RLock()",
        "_LOCK = contextlib.nullcontext()",
        _bridge("threads"),
    ),
    "timing-of-openings-dropped": Mutant(
        _ENGINE + "forest_engine/saltation.py",
        "  return v1 > 0.f && g1 >= 0.f;\n",
        "  return false;\n",
        _saltation("round"),
        past=False,
    ),
    "timing-of-box-openings-dropped": Mutant(
        _ENGINE + "forest_engine/saltation.py",
        "if (d < 0.f) { on = salt_on(d, v, curv, h, &t0, &r0); "
        "off = salt_off(d, v, curv, curv + acc, h, &t1, &r1); }",
        "if (d < 0.f) on = salt_on(d, v, curv, h, &t0, &r0);",
        _saltation("convex"),
        past=False,
    ),
    "timing-of-turning-bodies-dropped": Mutant(
        _ENGINE + "forest_engine/saltation.py",
        "s.fb[b][k] += f[6 * g + k]; s.tb[b][k] += f[6 * g + 3 + k];",
        "s.fb[b][k] += f[6 * g + k];",
        _saltation("convex"),
        past=False,
    ),
    "timing-of-events-one-by-one": Mutant(
        _ENGINE + "forest_engine/saltation.py",
        "    if (UNIFORM(j == e || (cj & 1) != off || dt < 0.f"
        " || (dt == 0.f && j > e))) continue;\n    for (int R = lane; R < nrow",
        "    continue;\n    for (int R = lane; R < nrow",
        _saltation("shortcuts"),
        past=False,
    ),
    "timing-of-full-solves-reversed": Mutant(
        _ENGINE + "forest_engine/saltation.py",
        "gain * (o.on_a[i] - s.tmp[i])",
        "gain * (s.tmp[i] - o.on_a[i])",
        _saltation("coupled"),
        past=False,
    ),
    "timing-of-grazing-gaps-unbounded": Mutant(
        _ENGINE + "forest_engine/saltation.py",
        "warp_sum(ja));\n  const float v = fabsf(ev[9]), "
        "bound = 0.5f * (v + sqrtf(v * v + 2.f * fabsf(acc) * eps));",
        "warp_sum(ja));\n  const float v = fabsf(ev[9]), bound = v;",
        ("nabla_test.py", "NablaTest.test_saltation0"),
        past=False,
    ),
    "constraint-force-sign": Mutant(
        _BRIDGE + "forward.py",
        "support.mul_m(m, d, d.qacc) - d.qfrc_smooth",
        "d.qfrc_smooth - support.mul_m(m, d, d.qacc)",
        _bridge("contact_sensors"),
        past=False,
    ),
}


def overlay(directory: pathlib.Path) -> pathlib.Path:
  """Fills directory, for PYTHONPATH, with copies of the two source trees and
  of the engine's checks."""
  skip = shutil.ignore_patterns("__pycache__")
  shutil.copytree(ENGINE, directory / "nablaengine", ignore=skip)
  installed = pathlib.Path(mujoco.__file__).parent
  (directory / "mujoco").mkdir()
  for entry in installed.iterdir():
    if entry.name not in ("mjx", "__pycache__"):
      (directory / "mujoco" / entry.name).symlink_to(entry)
  shutil.copytree(MJX, directory / "mujoco/mjx", ignore=skip)
  # (the checks import the engine next to them first: here there is none)
  shutil.copytree(SCRIPTS, directory / "scripts", ignore=skip)
  return directory


def command(directory: pathlib.Path, tests: tuple[str, ...]) -> list[str]:
  if tests[0] == "nabla_test.py":
    return [sys.executable, "-m", "mujoco_playground._src.nabla_test", *tests[1:]]
  if "/" in tests[0]:
    return [sys.executable, str(directory / "scripts" / tests[0]), *tests[1:]]
  file = directory / "mujoco/mjx/nabla" / tests[0]
  return [sys.executable, str(file), *tests[1:]]


def run(directory: pathlib.Path, tests: tuple[str, ...], log: pathlib.Path):
  path = [str(directory), *filter(None, [os.environ.get("PYTHONPATH")])]
  env = dict(
      os.environ, PYTHONPATH=os.pathsep.join(path),
      XLA_PYTHON_CLIENT_PREALLOCATE="false",
      DK_CACHE_DIR=str(directory / "cache"),
  )
  with open(log, "w", encoding="utf-8") as f:
    return subprocess.run(
        command(directory, tests), cwd=ROOT, env=env, stdout=f, stderr=f,
        check=False,
    ).returncode


def check(name: str, out: pathlib.Path) -> bool:
  """Whether the tests fail on the mutant, as they should."""
  mutant, start, log = MUTANTS[name], time.time(), out / f"{name}.log"
  package, _, file = mutant.file.partition("/")
  tree = "nablaengine" if package == "nablaengine" else "mujoco/mjx"
  with tempfile.TemporaryDirectory(prefix=name, dir=out) as directory:
    directory = overlay(pathlib.Path(directory))
    path = directory / tree / file
    source = path.read_text(encoding="utf-8")
    if source.count(mutant.old) != 1:
      raise ValueError(f"{name}: its text is not once in {mutant.file}")
    path.write_text(source.replace(mutant.old, mutant.new), encoding="utf-8")
    caught = run(directory, mutant.tests, log) != 0
  text = log.read_text(encoding="utf-8")
  # (a test that ran and failed, not one that could not start)
  ends = ("\nFAILED (", "\nOK", "  FAIL\n" if caught else "  ok\n")
  ran = any(end in text for end in ends)
  verdict = "caught" if caught and ran else "MISSED" if ran else "DID NOT RUN"
  print(f"{verdict:12s}{name} ({time.time() - start:.0f} s)", flush=True)
  return caught and ran


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("names", nargs="*", help="mutants (default: all)")
  parser.add_argument("--jobs", type=int, default=2)
  parser.add_argument("--out", type=pathlib.Path, help="keeps the logs here")
  args = parser.parse_args()
  names = args.names or list(MUTANTS)
  out = args.out or pathlib.Path(tempfile.mkdtemp(prefix="nabla_mutants_"))
  out.mkdir(parents=True, exist_ok=True)
  out = out.resolve()
  print(f"logs: {out}")
  with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
    caught = list(pool.map(lambda n: check(n, out), names))
  print(f"{sum(caught)} of {len(names)} caught")
  return 0 if all(caught) else 1


if __name__ == "__main__":
  sys.exit(main())
