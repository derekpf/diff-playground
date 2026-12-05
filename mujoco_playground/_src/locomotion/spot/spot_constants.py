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
"""Defines Spot quadruped constants."""

from etils import epath

from mujoco_playground._src import mjx_env

ROOT_PATH = mjx_env.ROOT_PATH / "locomotion" / "spot"
FEET_ONLY_FLAT_TERRAIN_XML = (
    ROOT_PATH / "xmls" / "scene_mjx_feetonly_flat_terrain.xml"
)
FULL_FLAT_TERRAIN_XML = ROOT_PATH / "xmls" / "scene_mjx_flat_terrain.xml"


def task_to_xml(task_name: str) -> epath.Path:
  # The full-collision model: the trunk cylinders and leg capsules also
  # collide with the floor, not only the feet.
  return {
      "flat_terrain": FULL_FLAT_TERRAIN_XML,
  }[task_name]


FEET_SITES = [
    "FL",
    "FR",
    "HL",
    "HR",
]

FEET_GEOMS = [
    "FL",
    "FR",
    "HL",
    "HR",
]

FEET_POS_SENSOR = [f"{site}_pos" for site in FEET_SITES]

# Collision geoms of the full-collision model that touch the floor only after a
# fall; Joystick ends an episode when one does. Lying on its side, Spot rests on
# its upper legs with the trunk clear of the floor, so those count too.
TRUNK_GEOMS = ["trunk_right", "trunk_left"]
UPPER_LEG_GEOMS = [f"{leg}_uleg_collision" for leg in ("fl", "fr", "hl", "hr")]
FALL_GEOMS = TRUNK_GEOMS + UPPER_LEG_GEOMS
FALL_FLOOR_SENSOR = [f"{geom}_floor_found" for geom in FALL_GEOMS]

ROOT_BODY = "body"

GRAVITY_SENSOR = "upvector"
GLOBAL_LINVEL_SENSOR = "global_linvel"
GLOBAL_ANGVEL_SENSOR = "global_angvel"
LOCAL_LINVEL_SENSOR = "local_linvel"
ACCELEROMETER_SENSOR = "accelerometer"
GYRO_SENSOR = "gyro"
