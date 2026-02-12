"""Decompose a robot URDF into spheres e.g., for collision checking."""

from __future__ import annotations

from typing import Literal
from pathlib import Path
import xml.etree.ElementTree as ET

import tyro
import yourdfpy
from loguru import logger

from ballpark import Robot


def _set_srdf_link_sphere_approximations(
    srdf_path: Path,
    link_spheres: dict[str, list],
) -> None:
    """Replace SRDF link_sphere_approximation data with newly computed spheres."""
    tree = ET.parse(srdf_path)
    root = tree.getroot()
    if root.tag != "robot":
        raise ValueError(f"Expected SRDF root tag 'robot', got '{root.tag}'")

    for elem in list(root.findall("link_sphere_approximation")):
        root.remove(elem)

    for link_name in sorted(link_spheres.keys()):
        approx = ET.SubElement(root, "link_sphere_approximation", {"link": link_name})
        for sphere in link_spheres[link_name]:
            center = " ".join(map(str, list(sphere.center)))
            ET.SubElement(
                approx,
                "sphere",
                {"center": center, "radius": str(float(sphere.radius))},
            )

    ET.indent(tree, space="  ")
    tree.write(srdf_path, encoding="utf-8", xml_declaration=True)


def main(
    robot_name: Literal["ur5", "panda", "yumi", "g1"] | None = None,
    urdf_path: Path | None = None,
    target_spheres: int = 40,
    output_path: Path = Path("spheres.json"),
    refine: bool = False,
) -> None:
    """Compute sphere decomposition for a robot URDF.

    Args:
        robot_name: Robot name from robot_descriptions (e.g., panda).
        urdf_path: Local URDF file path. Provide this or robot_name.
        target_spheres: Target sphere count across robot.
        output_path:
            Output file path.
            - `.json`: export Ballpark sphere JSON.
            - `.srdf`: replace `link_sphere_approximation` in that SRDF file.
        refine: If True, optimize sphere positions and radii using gradient descent.

    Examples:
        python scripts/spherize_robot.py --robot-name panda
        python scripts/spherize_robot.py --urdf-path /path/to/robot.urdf
        python scripts/spherize_robot.py --robot-name panda --refine
    """
    if (robot_name is None) == (urdf_path is None):
        raise ValueError("Provide exactly one of --robot-name or --urdf-path.")

    logger.info("Loading URDF...")
    if urdf_path is not None:
        urdf_obj = yourdfpy.URDF.load(urdf_path, load_collision_meshes=True)
    else:
        assert robot_name is not None
        from robot_descriptions.loaders.yourdfpy import load_robot_description

        urdf_obj = load_robot_description(f"{robot_name}_description")
        urdf_obj = yourdfpy.URDF(
            robot=urdf_obj.robot,
            filename_handler=urdf_obj._filename_handler,
            load_collision_meshes=True,
        )

    # Create Robot and compute spheres
    logger.info("Analyzing robot structure...")
    robot = Robot(urdf_obj)

    logger.info(f"Computing spheres (target={target_spheres})...")
    result = robot.spherize(target_spheres=target_spheres)

    # Optionally refine spheres
    if refine:
        logger.info("Refining spheres...")
        result = robot.refine(result)

    suffix = output_path.suffix.lower()
    if suffix == ".srdf":
        if not output_path.exists():
            raise FileNotFoundError(
                f"SRDF output path must already exist so it can be updated: {output_path}"
            )
        _set_srdf_link_sphere_approximations(output_path, result.link_spheres)
        logger.info(
            f"Updated SRDF {output_path} with link_sphere_approximation "
            f"(total spheres={result.num_spheres})"
        )
    else:
        result.save_json(output_path)
        logger.info(
            f"Exported spheres to {output_path} (total spheres={result.num_spheres})"
        )


if __name__ == "__main__":
    tyro.cli(main)
