import os
import trimesh
from typing import Optional, Dict, Any
from pathlib import Path
import logging

from config import settings
from modeling.ring_builder import RingBuilder

logger = logging.getLogger(__name__)

class ModelExporter:
    def __init__(self):
        self.ring_builder = RingBuilder()
        self.export_formats = {
            "obj": self._export_obj,
            "stl": self._export_stl,
            "gltf": self._export_gltf,
            "glb": self._export_glb,
            "ply": self._export_ply
        }

    async def export(
        self,
        model_id: str,
        format: str,
        include_stones: bool = True,
        separate_components: bool = False
    ) -> str:
        try:
            model_data = self.ring_builder.get_model(model_id)
            if not model_data:
                raise ValueError(f"Modelo {model_id} no encontrado")

            format = format.lower()
            if format not in self.export_formats:
                raise ValueError(f"Formato {format} no soportado")

            export_dir = settings.EXPORT_DIR / model_id
            export_dir.mkdir(parents=True, exist_ok=True)

            if separate_components and model_data.get("components"):
                file_paths = []

                for component_name, component_mesh in model_data["components"].items():
                    if component_mesh is None:
                        continue

                    if component_name == "stone" and not include_stones:
                        continue

                    filename = f"{model_data['type']}_{component_name}_{model_id[:8]}.{format}"
                    file_path = export_dir / filename

                    exporter = self.export_formats[format]
                    exporter(component_mesh, str(file_path))
                    file_paths.append(str(file_path))

                    logger.info(f"Componente {component_name} exportado a {file_path}")

                return file_paths[0] if file_paths else ""

            else:
                mesh = model_data["mesh"]

                if include_stones and model_data.get("stone_mesh"):
                    mesh = trimesh.util.concatenate([mesh, model_data["stone_mesh"]])

                filename = f"{model_data['type']}_{model_id[:8]}.{format}"
                file_path = export_dir / filename

                exporter = self.export_formats[format]
                exporter(mesh, str(file_path))

                logger.info(f"Modelo exportado a {file_path}")
                return str(file_path)

        except Exception as e:
            logger.error(f"Error exportando modelo: {e}")
            raise

    def _export_obj(self, mesh: trimesh.Trimesh, file_path: str):
        mesh.export(file_path, file_type="obj")

        mtl_path = file_path.replace(".obj", ".mtl")
        self._write_mtl_file(mtl_path)

    def _write_mtl_file(self, mtl_path: str):
        mtl_content = """# GabiMore Material Library
newmtl oro_blanco
Ka 0.25 0.25 0.20
Kd 0.75 0.75 0.70
Ks 0.80 0.80 0.80
Ns 100.0
Ni 1.45
d 1.0
illum 2

newmtl diamante
Ka 0.10 0.10 0.10
Kd 0.95 0.95 0.95
Ks 1.00 1.00 1.00
Ns 200.0
Ni 2.42
d 0.8
illum 2
"""
        with open(mtl_path, "w") as f:
            f.write(mtl_content)

    def _export_stl(self, mesh: trimesh.Trimesh, file_path: str):
        mesh.export(file_path, file_type="stl_ascii")

    def _export_gltf(self, mesh: trimesh.Trimesh, file_path: str):
        mesh.export(file_path, file_type="gltf")

    def _export_glb(self, mesh: trimesh.Trimesh, file_path: str):
        mesh.export(file_path, file_type="glb")

    def _export_ply(self, mesh: trimesh.Trimesh, file_path: str):
        mesh.export(file_path, file_type="ply")