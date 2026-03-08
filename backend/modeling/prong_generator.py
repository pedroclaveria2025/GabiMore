import numpy as np
import trimesh
from typing import Optional, List

class ProngGenerator:
    def __init__(self):
        self.prong_styles = {
            "prong_4_round": self._create_4_prongs_round,
            "prong_4_pointed": self._create_4_prongs_pointed,
            "prong_6_round": self._create_6_prongs_round,
            "prong_6_pointed": self._create_6_prongs_pointed
        }

    async def generate(
        self,
        stone_diameter: float,
        setting_style: str,
        head_height: float
    ) -> Optional[trimesh.Trimesh]:
        generator = self.prong_styles.get(setting_style)

        if generator:
            return generator(stone_diameter, head_height)

        return None

    def _create_single_prong(
        self,
        height: float,
        base_radius: float = 0.4,
        tip_radius: float = 0.2,
        pointed: bool = False
    ) -> trimesh.Trimesh:
        if pointed:
            prong = trimesh.creation.cone(
                radius=base_radius,
                height=height,
                sections=8
            )
        else:
            bottom_part = trimesh.creation.cylinder(
                radius=base_radius,
                height=height * 0.7,
                sections=8
            )

            top_part = trimesh.creation.cone(
                radius=base_radius,
                height=height * 0.3,
                sections=8
            )
            top_part.apply_translation([0, 0, height * 0.7])

            sphere = trimesh.creation.icosphere(radius=tip_radius)
            sphere.apply_translation([0, 0, height])

            prong = trimesh.util.concatenate([bottom_part, top_part, sphere])

        return prong

    def _create_4_prongs_round(self, stone_diameter: float, head_height: float) -> trimesh.Trimesh:
        prong_height = head_height * 0.8
        radius = stone_diameter / 2 + 0.2

        prongs = []
        positions = [
            [radius, 0, 0],
            [-radius, 0, 0],
            [0, radius, 0],
            [0, -radius, 0]
        ]

        for pos in positions:
            prong = self._create_single_prong(prong_height, pointed=False)

            direction = np.array(pos) / np.linalg.norm(pos)
            angle = np.radians(15)
            axis = np.cross([0, 0, 1], direction)

            if np.linalg.norm(axis) > 0:
                axis = axis / np.linalg.norm(axis)
                rotation_matrix = trimesh.transformations.rotation_matrix(angle, axis)
                prong.apply_transform(rotation_matrix)

            prong.apply_translation(pos)
            prongs.append(prong)

        return trimesh.util.concatenate(prongs)

    def _create_4_prongs_pointed(self, stone_diameter: float, head_height: float) -> trimesh.Trimesh:
        prong_height = head_height * 0.8
        radius = stone_diameter / 2 + 0.2

        prongs = []
        positions = [
            [radius, 0, 0],
            [-radius, 0, 0],
            [0, radius, 0],
            [0, -radius, 0]
        ]

        for pos in positions:
            prong = self._create_single_prong(prong_height, pointed=True)

            direction = np.array(pos) / np.linalg.norm(pos)
            angle = np.radians(12)
            axis = np.cross([0, 0, 1], direction)

            if np.linalg.norm(axis) > 0:
                axis = axis / np.linalg.norm(axis)
                rotation_matrix = trimesh.transformations.rotation_matrix(angle, axis)
                prong.apply_transform(rotation_matrix)

            prong.apply_translation(pos)
            prongs.append(prong)

        return trimesh.util.concatenate(prongs)

    def _create_6_prongs_round(self, stone_diameter: float, head_height: float) -> trimesh.Trimesh:
        prong_height = head_height * 0.8
        radius = stone_diameter / 2 + 0.2

        prongs = []
        angles = np.linspace(0, 2 * np.pi, 6, endpoint=False)

        for angle in angles:
            x = radius * np.cos(angle)
            y = radius * np.sin(angle)

            prong = self._create_single_prong(prong_height, base_radius=0.35, pointed=False)

            direction = np.array([x, y, 0]) / radius
            tilt_angle = np.radians(12)
            axis = np.cross([0, 0, 1], direction)

            if np.linalg.norm(axis) > 0:
                axis = axis / np.linalg.norm(axis)
                rotation_matrix = trimesh.transformations.rotation_matrix(tilt_angle, axis)
                prong.apply_transform(rotation_matrix)

            prong.apply_translation([x, y, 0])
            prongs.append(prong)

        return trimesh.util.concatenate(prongs)

    def _create_6_prongs_pointed(self, stone_diameter: float, head_height: float) -> trimesh.Trimesh:
        prong_height = head_height * 0.8
        radius = stone_diameter / 2 + 0.2

        prongs = []
        angles = np.linspace(0, 2 * np.pi, 6, endpoint=False)

        for angle in angles:
            x = radius * np.cos(angle)
            y = radius * np.sin(angle)

            prong = self._create_single_prong(prong_height, base_radius=0.35, pointed=True)

            direction = np.array([x, y, 0]) / radius
            tilt_angle = np.radians(10)
            axis = np.cross([0, 0, 1], direction)

            if np.linalg.norm(axis) > 0:
                axis = axis / np.linalg.norm(axis)
                rotation_matrix = trimesh.transformations.rotation_matrix(tilt_angle, axis)
                prong.apply_transform(rotation_matrix)

            prong.apply_translation([x, y, 0])
            prongs.append(prong)

        return trimesh.util.concatenate(prongs)