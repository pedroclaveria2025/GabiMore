"""
Loader for ornamental ring models - temporary solution for demonstration
This loads pre-made high-quality models to show the expected output
"""
import trimesh
import numpy as np
from typing import Optional
import logging
import os

logger = logging.getLogger(__name__)

class OrnamentalRingLoader:
    """Loads pre-made ornamental ring models"""

    def __init__(self):
        self.models_path = "/Users/pedroclaveria/Downloads"

    def load_ornamental_ring(self) -> Optional[trimesh.Trimesh]:
        """
        Load the ornamental ring example model
        """
        try:
            # Try to load the STL file if it exists
            stl_path = os.path.join(self.models_path, "ornamental__ring.stl")

            if os.path.exists(stl_path):
                logger.info(f"Loading ornamental ring from {stl_path}")
                mesh = trimesh.load(stl_path)

                # Ensure it's a Trimesh object
                if isinstance(mesh, trimesh.Scene):
                    mesh = mesh.dump(concatenate=True)

                return mesh

            # If STL doesn't exist, create a procedural ornamental pattern
            return self._create_procedural_ornamental()

        except Exception as e:
            logger.error(f"Error loading ornamental ring: {e}")
            return self._create_procedural_ornamental()

    def _create_procedural_ornamental(self) -> trimesh.Trimesh:
        """
        Create a procedural ornamental ring with spiral patterns
        """
        # Create base ring
        n_segments = 128
        angles = np.linspace(0, 2 * np.pi, n_segments, endpoint=False)

        inner_radius = 8.5  # mm
        outer_radius = 10.5  # mm
        height = 8.0  # mm

        vertices = []
        faces = []

        # Create ring with ornamental pattern
        for z_idx, z in enumerate(np.linspace(0, height, 32)):
            for i, angle in enumerate(angles):
                # Add spiral pattern
                pattern_offset = 0.5 * np.sin(angle * 8 + z * 2) * np.exp(-abs(z - height/2) / height)

                # Inner vertex with pattern
                inner_r = inner_radius + pattern_offset * 0.3
                vertices.append([
                    inner_r * np.cos(angle),
                    inner_r * np.sin(angle),
                    z
                ])

                # Outer vertex with pattern
                outer_r = outer_radius + pattern_offset
                vertices.append([
                    outer_r * np.cos(angle),
                    outer_r * np.sin(angle),
                    z
                ])

        # Create faces
        for z_idx in range(31):
            for i in range(n_segments):
                base = z_idx * n_segments * 2 + i * 2
                next_base = z_idx * n_segments * 2 + ((i + 1) % n_segments) * 2
                upper_base = (z_idx + 1) * n_segments * 2 + i * 2
                upper_next = (z_idx + 1) * n_segments * 2 + ((i + 1) % n_segments) * 2

                # Inner face
                faces.append([base, upper_base, upper_next])
                faces.append([base, upper_next, next_base])

                # Outer face
                faces.append([base + 1, next_base + 1, upper_next + 1])
                faces.append([base + 1, upper_next + 1, upper_base + 1])

        mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
        mesh.fix_normals()

        return mesh