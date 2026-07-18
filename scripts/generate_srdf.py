"""Generate a MoveIt-style self-collision SRDF from a spherized URDF.

Reads the sphere collision geometry straight out of the URDF and emits the
self-collision mask from it -- no MoveIt/ROS setup required, and no
re-spherization. Use ``scripts/spherize_robot.py`` +
``scripts/save_spheres_to_urdf.py`` if you still need to build the spherized
URDF itself.

Examples:
    python scripts/generate_srdf.py panda/panda_spherized.urdf
    python scripts/generate_srdf.py panda/panda_spherized.urdf --n-samples 20000
    python scripts/generate_srdf.py panda/panda_spherized.urdf --output-dir out
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import tyro
import xmltodict
import yourdfpy
from loguru import logger

from ballpark import Robot, RobotSpheresResult, Sphere, SRDFParams


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def _extract_spheres(urdf_xml: dict[str, Any]) -> dict[str, list[Sphere]]:
    """Read each link's sphere collision geometry out of a spherized URDF.

    Non-sphere collision geometry is ignored; a link with any of it is reported
    so it's obvious the URDF wasn't fully spherized.
    """
    link_spheres: dict[str, list[Sphere]] = {}
    non_sphere_links: list[str] = []

    for link in _as_list(urdf_xml["robot"]["link"]):
        name = link.get("@name")
        spheres: list[Sphere] = []
        has_non_sphere = False

        for collision in _as_list(link.get("collision")):
            geometry = collision.get("geometry") or {}
            if "sphere" not in geometry:
                has_non_sphere = True
                continue
            origin = collision.get("origin") or {}
            center = np.fromstring(origin.get("@xyz", "0 0 0"), sep=" ")
            spheres.append(
                Sphere(
                    center=center,
                    radius=np.float64(geometry["sphere"]["@radius"]),
                )
            )

        if has_non_sphere:
            non_sphere_links.append(name)
        if spheres:
            link_spheres[name] = spheres

    if non_sphere_links:
        logger.warning(
            "Ignoring non-sphere collision geometry on: "
            + ", ".join(non_sphere_links)
        )

    return link_spheres


def main(
    input_urdf: Path,
    output_dir: Path | None = None,
    n_samples: int = 10000,
    contact_margin: float = 0.0,
    seed: int = 0,
) -> None:
    """Generate a self-collision SRDF from an already-spherized URDF.

    Args:
        input_urdf: Path to the spherized URDF (collisions are spheres).
        output_dir: Where to write the SRDF. Defaults to the input URDF's folder.
        n_samples: Random configurations sampled for the collision matrix.
        contact_margin: Spheres closer than this signed distance count as
            colliding (positive = more conservative, disables fewer pairs).
        seed: Random seed for configuration sampling.
    """
    if not input_urdf.is_file():
        raise SystemExit(f"Input URDF not found: {input_urdf}")

    out_dir = output_dir or input_urdf.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    srdf_path = out_dir / f"{input_urdf.stem}.srdf"

    logger.info(f"Loading URDF {input_urdf}...")
    urdf_obj = yourdfpy.URDF.load(str(input_urdf), load_collision_meshes=True)
    robot = Robot(urdf_obj)

    with input_urdf.open() as f:
        urdf_xml = xmltodict.parse(f.read())
    result = RobotSpheresResult(link_spheres=_extract_spheres(urdf_xml))
    if result.num_spheres == 0:
        raise SystemExit(
            f"No sphere collision geometry found in {input_urdf}; "
            "is this URDF spherized?"
        )
    logger.info(
        f"Read {result.num_spheres} spheres across {len(result.link_spheres)} links."
    )

    logger.info("Generating self-collision SRDF...")
    srdf = robot.generate_srdf(
        result,
        params=SRDFParams(
            n_samples=n_samples, contact_margin=contact_margin, seed=seed
        ),
    )
    srdf.save(srdf_path)
    logger.info(f"Wrote {srdf_path} ({len(srdf.disabled_pairs)} disabled pairs).")


if __name__ == "__main__":
    tyro.cli(main)
