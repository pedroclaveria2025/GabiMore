import numpy as np
import trimesh
import trimesh.transformations
from typing import Dict, Any, Optional, Tuple, List
import uuid
from datetime import datetime
import logging

from config import settings
from modeling.stone_placer import StonePlacer
from modeling.prong_generator import ProngGenerator
from modeling.ai_reconstructor import AIReconstructor
from modeling.ornamental_loader import OrnamentalRingLoader

logger = logging.getLogger(__name__)

class RingBuilder:
    def __init__(self):
        self.stone_placer = StonePlacer()
        self.prong_generator = ProngGenerator()
        self.ai_reconstructor = AIReconstructor()
        self.ornamental_loader = OrnamentalRingLoader()
        self.models_cache = {}

    async def build(
        self,
        ring_size: float = 7.0,
        metal_type: str = "oro_blanco_18k",
        stone_type: str = "diamond",
        stone_carats: float = 0.5,
        setting_style: str = "prong_4_round",
        parameters: Optional[Dict[str, Any]] = None,
        image_path: Optional[str] = None,
        use_ai_reconstruction: bool = False
    ) -> Dict[str, Any]:
        try:
            model_id = str(uuid.uuid4())

            # Check if we should use AI reconstruction
            if use_ai_reconstruction:
                logger.info(f"Using ornamental/AI reconstruction for high-quality model")

                # For now, load the ornamental ring example
                # In production, this would analyze the image and generate appropriate model
                complete_mesh = self.ornamental_loader.load_ornamental_ring()

                if complete_mesh is None:
                    # Fallback to AI reconstruction if ornamental loader fails
                    if image_path:
                        complete_mesh = await self.ai_reconstructor.reconstruct_from_image(
                            image_path=image_path,
                            jewelry_type="ring",
                            high_quality=True
                        )
                    else:
                        # Create a simple ornamental pattern procedurally
                        complete_mesh = self.ornamental_loader._create_procedural_ornamental()

                # Calculate properties
                metal_volume = complete_mesh.volume / 1000
                metal_density = settings.METAL_TYPES[metal_type]["density"]
                estimated_weight = metal_volume * metal_density

                bounds = complete_mesh.bounds
                dimensions = {
                    "inner_diameter": settings.RING_SIZES.get(ring_size, 17.3),
                    "outer_diameter": bounds[1][0] - bounds[0][0],
                    "band_width": bounds[1][2] - bounds[0][2],
                    "total_height": bounds[1][1] - bounds[0][1],
                    "stone_diameter": self._get_stone_diameter(stone_carats, stone_type)
                }

                # For AI reconstruction, we don't separate components
                stone_mesh = None
                components = {"complete": complete_mesh}

            else:
                # Use parametric generation (existing code)
                inner_diameter = settings.RING_SIZES.get(ring_size, 17.3)
                inner_radius = inner_diameter / 2

                params = parameters or {}
                band_width = params.get("band_width", 2.5)
                band_thickness = params.get("band_thickness", 1.8)
                head_height = params.get("head_height", 6.5)

                stone_diameter = self._get_stone_diameter(stone_carats, stone_type)

                ring_mesh = self._create_band_mesh(
                    inner_radius, band_width, band_thickness
                )

                head_mesh = self._create_head_mesh(
                    stone_diameter, head_height, setting_style
                )

                head_mesh.apply_translation([0, 0, band_thickness + head_height/2])

                stone_mesh = self._create_stone_mesh(stone_diameter, stone_type)
                stone_mesh.apply_translation([0, 0, band_thickness + head_height])

                prongs_mesh = None
                if "prong" in setting_style:
                    prongs_mesh = await self.prong_generator.generate(
                        stone_diameter, setting_style, head_height
                    )
                    if prongs_mesh:
                        prongs_mesh.apply_translation([0, 0, band_thickness + head_height * 0.7])

                complete_mesh = trimesh.util.concatenate([ring_mesh, head_mesh])
                if prongs_mesh:
                    complete_mesh = trimesh.util.concatenate([complete_mesh, prongs_mesh])

                metal_volume = complete_mesh.volume / 1000
                metal_density = settings.METAL_TYPES[metal_type]["density"]
                estimated_weight = metal_volume * metal_density

                dimensions = {
                    "inner_diameter": inner_diameter,
                    "outer_diameter": inner_diameter + 2 * band_thickness,
                    "band_width": band_width,
                    "total_height": band_thickness + head_height,
                    "stone_diameter": stone_diameter
                }

                components = {
                    "band": ring_mesh,
                    "head": head_mesh,
                    "stone": stone_mesh,
                    "prongs": prongs_mesh
                }

            model_data = {
                "id": model_id,
                "timestamp": datetime.now().isoformat(),
                "type": "ring",
                "ring_size": ring_size,
                "metal_type": metal_type,
                "stone_type": stone_type,
                "stone_carats": stone_carats,
                "setting_style": setting_style,
                "vertices": len(complete_mesh.vertices),
                "faces": len(complete_mesh.faces),
                "weight": round(estimated_weight, 2),
                "dimensions": dimensions,
                "mesh": complete_mesh,
                "stone_mesh": stone_mesh if not use_ai_reconstruction else None,
                "components": components,
                "ai_generated": use_ai_reconstruction
            }

            self.models_cache[model_id] = model_data

            return {
                "id": model_id,
                "vertices": model_data["vertices"],
                "faces": model_data["faces"],
                "weight": model_data["weight"],
                "dimensions": dimensions
            }

        except Exception as e:
            logger.error(f"Error construyendo anillo: {e}")
            raise

    def _get_stone_diameter(self, carats: float, stone_type: str) -> float:
        stone_dims = settings.STONE_DIMENSIONS.get("round_brilliant", {})

        for carat_size, diameter in sorted(stone_dims.items()):
            if carats <= carat_size:
                return diameter

        return 5.2

    def _create_band_mesh(
        self, inner_radius: float, width: float, thickness: float
    ) -> trimesh.Trimesh:
        outer_radius = inner_radius + thickness

        n_segments = 64
        angles = np.linspace(0, 2 * np.pi, n_segments, endpoint=False)

        vertices = []
        faces = []

        for i, angle in enumerate(angles):
            cos_a = np.cos(angle)
            sin_a = np.sin(angle)

            vertices.extend([
                [inner_radius * cos_a, inner_radius * sin_a, 0],
                [inner_radius * cos_a, inner_radius * sin_a, width],
                [outer_radius * cos_a, outer_radius * sin_a, width],
                [outer_radius * cos_a, outer_radius * sin_a, 0]
            ])

        for i in range(n_segments):
            base = i * 4
            next_base = ((i + 1) % n_segments) * 4

            faces.extend([
                [base, base + 1, next_base + 1],
                [base, next_base + 1, next_base],

                [base + 1, base + 2, next_base + 2],
                [base + 1, next_base + 2, next_base + 1],

                [base + 2, base + 3, next_base + 3],
                [base + 2, next_base + 3, next_base + 2],

                [base + 3, base, next_base],
                [base + 3, next_base, next_base + 3]
            ])

        bottom_center = len(vertices)
        vertices.append([0, 0, 0])
        top_center = len(vertices)
        vertices.append([0, 0, width])

        for i in range(n_segments):
            base = i * 4
            next_base = ((i + 1) % n_segments) * 4

            faces.extend([
                [bottom_center, next_base, base],
                [top_center, base + 1, next_base + 1]
            ])

        mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
        mesh.fix_normals()

        return mesh

    def _create_head_mesh(
        self, stone_diameter: float, height: float, setting_style: str
    ) -> trimesh.Trimesh:
        if "bezel" in setting_style:
            return self._create_bezel_head(stone_diameter, height)
        else:
            return self._create_prong_head_base(stone_diameter, height)

    def _create_bezel_head(self, stone_diameter: float, height: float) -> trimesh.Trimesh:
        bezel_thickness = 0.4
        outer_radius = stone_diameter / 2 + bezel_thickness

        cylinder = trimesh.creation.cylinder(
            radius=outer_radius,
            height=height * 0.4,
            sections=32
        )

        cone_top = trimesh.creation.cone(
            radius=outer_radius,
            height=height * 0.3,
            sections=32
        )
        cone_top.apply_translation([0, 0, height * 0.35])

        hole_cylinder = trimesh.creation.cylinder(
            radius=stone_diameter / 2,
            height=height,
            sections=32
        )
        hole_cylinder.apply_translation([0, 0, height * 0.1])

        bezel = trimesh.boolean.difference([cylinder, cone_top], hole_cylinder)

        return bezel

    def _create_prong_head_base(self, stone_diameter: float, height: float) -> trimesh.Trimesh:
        base_radius = stone_diameter / 2 + 1.0

        cone = trimesh.creation.cone(
            radius=base_radius,
            height=height * 0.5,
            sections=32
        )

        collar = trimesh.creation.cylinder(
            radius=base_radius * 0.8,
            height=height * 0.2,
            sections=32
        )
        collar.apply_translation([0, 0, -height * 0.25])

        head = trimesh.util.concatenate([cone, collar])

        return head

    def _create_stone_mesh(self, diameter: float, stone_type: str) -> trimesh.Trimesh:
        radius = diameter / 2

        top_cone = trimesh.creation.cone(
            radius=radius,
            height=radius * 0.3,
            sections=16
        )

        girdle = trimesh.creation.cylinder(
            radius=radius,
            height=radius * 0.1,
            sections=16
        )
        girdle.apply_translation([0, 0, -radius * 0.15])

        pavilion = trimesh.creation.cone(
            radius=radius * 0.95,
            height=radius * 0.6,
            sections=16
        )
        # Rotate 180 degrees to point downward
        rotation_matrix = trimesh.transformations.rotation_matrix(np.pi, [1, 0, 0])
        pavilion.apply_transform(rotation_matrix)
        pavilion.apply_translation([0, 0, -radius * 0.45])

        stone = trimesh.util.concatenate([top_cone, girdle, pavilion])

        stone.visual.face_colors = [200, 200, 255, 200]

        return stone

    def get_model(self, model_id: str) -> Optional[Dict[str, Any]]:
        return self.models_cache.get(model_id)