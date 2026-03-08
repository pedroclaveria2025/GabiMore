import numpy as np
import trimesh
import trimesh.transformations
from typing import List, Tuple, Optional

class StonePlacer:
    def __init__(self):
        self.stone_library = {}

    def place_center_stone(
        self,
        stone_diameter: float,
        height: float,
        stone_type: str = "diamond"
    ) -> trimesh.Trimesh:
        return self._create_brilliant_cut(stone_diameter)

    def place_side_stones(
        self,
        center_diameter: float,
        side_stone_size: float,
        count: int,
        pattern: str = "symmetric"
    ) -> List[trimesh.Trimesh]:
        stones = []

        if pattern == "symmetric" and count == 2:
            offset = center_diameter / 2 + side_stone_size / 2 + 1.0

            for x_offset in [-offset, offset]:
                stone = self._create_brilliant_cut(side_stone_size)
                stone.apply_translation([x_offset, 0, 0])
                stones.append(stone)

        elif pattern == "halo":
            radius = center_diameter / 2 + side_stone_size / 2 + 0.5
            angles = np.linspace(0, 2 * np.pi, count, endpoint=False)

            for angle in angles:
                stone = self._create_brilliant_cut(side_stone_size)
                x = radius * np.cos(angle)
                y = radius * np.sin(angle)
                stone.apply_translation([x, y, 0])
                stones.append(stone)

        return stones

    def _create_brilliant_cut(self, diameter: float) -> trimesh.Trimesh:
        radius = diameter / 2

        crown_height = radius * 0.3
        girdle_height = radius * 0.1
        pavilion_height = radius * 0.6

        crown = trimesh.creation.cone(
            radius=radius,
            height=crown_height,
            sections=16
        )

        girdle = trimesh.creation.cylinder(
            radius=radius,
            height=girdle_height,
            sections=16
        )
        girdle.apply_translation([0, 0, -crown_height/2 - girdle_height/2])

        pavilion = trimesh.creation.cone(
            radius=radius * 0.95,
            height=pavilion_height,
            sections=16
        )
        # Rotate 180 degrees to point downward
        rotation_matrix = trimesh.transformations.rotation_matrix(np.pi, [1, 0, 0])
        pavilion.apply_transform(rotation_matrix)
        pavilion.apply_translation([0, 0, -crown_height/2 - girdle_height - pavilion_height/2])

        stone = trimesh.util.concatenate([crown, girdle, pavilion])

        return stone

    def _create_princess_cut(self, size: float) -> trimesh.Trimesh:
        half_size = size / 2

        vertices = [
            [-half_size, -half_size, 0],
            [half_size, -half_size, 0],
            [half_size, half_size, 0],
            [-half_size, half_size, 0],

            [-half_size * 0.9, -half_size * 0.9, size * 0.3],
            [half_size * 0.9, -half_size * 0.9, size * 0.3],
            [half_size * 0.9, half_size * 0.9, size * 0.3],
            [-half_size * 0.9, half_size * 0.9, size * 0.3],

            [0, 0, -size * 0.5]
        ]

        faces = [
            [0, 1, 5], [0, 5, 4],
            [1, 2, 6], [1, 6, 5],
            [2, 3, 7], [2, 7, 6],
            [3, 0, 4], [3, 4, 7],

            [4, 5, 6], [4, 6, 7],

            [0, 8, 1],
            [1, 8, 2],
            [2, 8, 3],
            [3, 8, 0]
        ]

        return trimesh.Trimesh(vertices=vertices, faces=faces)