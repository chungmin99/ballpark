#!/usr/bin/env python3
"""Visualize a URDF file in the browser with interactive joint sliders.

Loads a local URDF with yourdfpy and serves it via viser. Use this to
inspect a robot's meshes (visual and/or collision) and sweep its joints.

Usage:
    python scripts/visualize_urdf.py --urdf_path panda/panda_femto.urdf
    python scripts/visualize_urdf.py --urdf_path panda/panda_femto.urdf --collision
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import tyro
import viser
import yourdfpy
from viser.extras import ViserUrdf


def main(
    urdf_path: Path,
    collision: bool = False,
    port: int = 8080,
    gripper_joints: tuple[str, ...] = ("panda_finger_joint1", "panda_finger_joint2"),
    gripper_travel: float = 0.04,
    gripper_offset: float = 0.0,
) -> None:
    """Visualize a URDF file with forward kinematics.

    Args:
        urdf_path: Path to the .urdf file to visualize.
        collision: Load collision meshes instead of visual meshes.
        port: Port for the viser web server.
        gripper_joints: Joint names driven together by a single open/close
            slider. Any of these that are ``fixed`` in the URDF are converted to
            ``prismatic`` so the gripper can actually move.
        gripper_travel: Travel (meters) of the open/close slider, used only for
            URDFs whose gripper joints declare no limits.
        gripper_offset: Constant displacement (meters) added to every gripper
            joint. Needed only for URDFs whose finger origins sit off the hand
            centerline (e.g. ``panda.urdf`` wants ``--gripper_offset -0.065``).
    """
    print(f"Loading URDF: {urdf_path}...")
    urdf = yourdfpy.URDF.load(
        str(urdf_path),
        load_meshes=not collision,
        load_collision_meshes=collision,
        build_scene_graph=True,
        build_collision_scene_graph=collision,
    )

    # Make the gripper drivable: a Panda's finger joints are often authored as
    # `fixed`, so convert any present gripper joints to prismatic and give them a
    # travel limit. Their axes already point in opposing directions, so a single
    # travel value opens/closes both fingers symmetrically.
    gripper_joint_names = [n for n in gripper_joints if n in urdf.joint_map]

    def declared_limit(name: str) -> yourdfpy.Limit | None:
        limit = urdf.joint_map[name].limit
        if limit is None or limit.lower is None or limit.upper is None:
            return None
        return limit

    # Span the tightest range the gripper joints agree on, so the slider can
    # never drive the fingers into each other. Fall back to the default travel
    # only for URDFs that declare no limits at all.
    declared = [lim for n in gripper_joint_names if (lim := declared_limit(n))]
    if declared:
        travel_lower = max(lim.lower for lim in declared)
        travel_upper = min(lim.upper for lim in declared)
    else:
        travel_lower, travel_upper = 0.0, float(gripper_travel)
    for name in gripper_joint_names:
        joint = urdf.joint_map[name]
        if joint.type == "fixed":
            joint.type = "prismatic"
        if declared_limit(name) is None:
            joint.limit = yourdfpy.Limit(lower=travel_lower, upper=travel_upper)
    if gripper_joint_names:
        urdf._update_actuated_joints()
        # Newly actuated joints add DOFs; resize the internal config buffer.
        urdf._cfg = urdf.zero_cfg

    server = viser.ViserServer(port=port)
    server.scene.add_grid("/ground", width=2, height=2, cell_size=0.1)
    urdf_vis = ViserUrdf(
        server,
        urdf,
        root_node_name="/robot",
        load_meshes=not collision,
        load_collision_meshes=collision,
    )

    gripper_joint_set = set(gripper_joint_names)

    # One slider per actuated joint, spanning its limits. Gripper joints are
    # excluded here and driven together by a single open/close slider below.
    sliders: dict[str, viser.GuiInputHandle[float]] = {}
    initial_values: dict[str, float] = {}
    with server.gui.add_folder("Joints"):
        for joint_name in urdf.actuated_joint_names:
            if joint_name in gripper_joint_set:
                continue
            joint = urdf.joint_map[joint_name]
            lower = joint.limit.lower if joint.limit and joint.limit.lower is not None else -np.pi
            upper = joint.limit.upper if joint.limit and joint.limit.upper is not None else np.pi
            init = (lower + upper) / 2.0
            sliders[joint_name] = server.gui.add_slider(
                joint_name,
                min=float(lower),
                max=float(upper),
                step=1e-3,
                initial_value=float(init),
            )
            initial_values[joint_name] = float(init)

    # Single slider controlling all gripper joints together (closed -> open).
    gripper_slider: viser.GuiInputHandle[float] | None = None
    if gripper_joint_names:
        with server.gui.add_folder("Gripper"):
            gripper_slider = server.gui.add_slider(
                "open",
                min=float(travel_lower),
                max=float(travel_upper),
                step=1e-4,
                initial_value=float(travel_upper),
            )

    reset_button = server.gui.add_button("Reset joints")

    @reset_button.on_click
    def _(_) -> None:
        for joint_name, slider in sliders.items():
            slider.value = initial_values[joint_name]
        if gripper_slider is not None:
            gripper_slider.value = gripper_slider.max

    def current_cfg() -> np.ndarray:
        values = []
        for joint_name in urdf.actuated_joint_names:
            if joint_name in gripper_joint_set:
                base = gripper_slider.value if gripper_slider is not None else 0.0
                values.append(base + gripper_offset)
            else:
                values.append(sliders[joint_name].value)
        return np.array(values)

    urdf_vis.update_cfg(current_cfg())

    print(f"Visualization ready at http://localhost:{port}")
    while True:
        urdf_vis.update_cfg(current_cfg())
        time.sleep(0.02)


if __name__ == "__main__":
    tyro.cli(main)
