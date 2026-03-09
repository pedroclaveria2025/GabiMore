#!/usr/bin/env python3
"""
displacement_pipeline.py — Pipeline completo de displacement mapping
Integra DeepBump + Blender para crear modelos con micro-detalles
"""

import os
import logging
import asyncio
import subprocess
import tempfile
import shutil
from typing import Dict, Any, Optional, List
from blender_displacement import BlenderDisplacementProcessor

logger = logging.getLogger(__name__)

class DisplacementPipeline:
    def __init__(self, deepbump_cli_path: str = None, blender_path: str = None):
        # Rutas por default
        if deepbump_cli_path is None:
            deepbump_cli_path = os.path.join(os.path.dirname(__file__), "deepbump_cli")

        if blender_path is None:
            blender_path = "/Applications/Blender.app/Contents/MacOS/Blender"

        self.deepbump_path = deepbump_cli_path
        self.deepbump_cli = os.path.join(deepbump_cli_path, "cli.py")

        if not os.path.exists(self.deepbump_cli):
            raise RuntimeError(f"DeepBump CLI no encontrado: {self.deepbump_cli}")

        # Inicializar Blender processor
        self.blender_processor = BlenderDisplacementProcessor(blender_path)

        logger.info("DisplacementPipeline inicializado")

    async def process_model_with_displacement(
        self,
        model_path: str,
        reference_image: str,
        displacement_strength: float = 0.05,
        subdivision_levels: int = 2,
        use_tiling: bool = True,
        cleanup_intermediates: bool = True
    ) -> Dict[str, Any]:
        """
        Proceso completo: imagen → normal map → height map → displacement en Blender

        Args:
            model_path: Ruta al modelo GLB/OBJ
            reference_image: Imagen de referencia para generar displacement
            displacement_strength: Intensidad del displacement (0.01-0.2)
            subdivision_levels: Niveles de subdivisión (1-4)
            use_tiling: Si hacer tiling en DeepBump
            cleanup_intermediates: Limpiar archivos temporales

        Returns:
            Dict con rutas y metadatos del proceso
        """

        logger.info(f"=== DISPLACEMENT PIPELINE ===")
        logger.info(f"Modelo: {model_path}")
        logger.info(f"Imagen: {reference_image}")
        logger.info(f"Strength: {displacement_strength}, Subdivisions: {subdivision_levels}")

        # Directorio temporal para todo el pipeline
        temp_dir = tempfile.mkdtemp(prefix="displacement_pipeline_")

        try:
            # Paso 1: Generar normal map con DeepBump
            logger.info("PASO 1: Generando normal map...")
            normal_map_path = await self._generate_normal_map(
                reference_image,
                temp_dir,
                use_tiling
            )

            # Paso 2: Generar height map desde normal map
            logger.info("PASO 2: Generando height map...")
            height_map_path = await self._generate_height_map(
                normal_map_path,
                temp_dir
            )

            # Paso 3: Aplicar displacement en Blender
            logger.info("PASO 3: Aplicando displacement en Blender...")
            blender_result = await self.blender_processor.apply_displacement(
                model_path,
                height_map_path,
                normal_map_path,
                displacement_strength,
                subdivision_levels
            )

            # Copiar archivos finales a ubicación permanente
            final_dir = tempfile.mkdtemp(prefix="displacement_final_")

            displaced_glb = None
            displaced_fbx = None

            if blender_result.get("displaced_glb"):
                displaced_glb = os.path.join(final_dir, "displaced_model.glb")
                shutil.copy2(blender_result["displaced_glb"], displaced_glb)

            if blender_result.get("displaced_fbx"):
                displaced_fbx = os.path.join(final_dir, "displaced_model.fbx")
                shutil.copy2(blender_result["displaced_fbx"], displaced_fbx)

            # Copiar mapas para referencia
            final_normal_map = os.path.join(final_dir, "normal_map.png")
            final_height_map = os.path.join(final_dir, "height_map.png")
            shutil.copy2(normal_map_path, final_normal_map)
            shutil.copy2(height_map_path, final_height_map)

            result = {
                "success": True,
                "output_dir": final_dir,
                "displaced_glb": displaced_glb,
                "displaced_fbx": displaced_fbx,
                "normal_map": final_normal_map,
                "height_map": final_height_map,
                "original_model": model_path,
                "reference_image": reference_image,
                "displacement_strength": displacement_strength,
                "subdivision_levels": subdivision_levels,
                "pipeline_log": blender_result.get("log", ""),
                "file_sizes": self._get_file_sizes([displaced_glb, displaced_fbx])
            }

            logger.info("DISPLACEMENT PIPELINE COMPLETADO ✅")
            logger.info(f"Output dir: {final_dir}")

            return result

        except Exception as e:
            logger.error(f"Error en displacement pipeline: {e}")
            return {
                "success": False,
                "error": str(e),
                "temp_dir": temp_dir
            }

        finally:
            # Cleanup archivos temporales intermedios
            if cleanup_intermediates:
                try:
                    shutil.rmtree(temp_dir)
                    if "blender_result" in locals() and blender_result.get("output_dir"):
                        shutil.rmtree(blender_result["output_dir"])
                except:
                    pass

    async def _generate_normal_map(self, image_path: str, temp_dir: str, use_tiling: bool) -> str:
        """Genera normal map usando DeepBump."""
        normal_map_path = os.path.join(temp_dir, "normal_map.png")

        cmd = [
            "python3", self.deepbump_cli,
            image_path,
            normal_map_path,
            "color_to_normals"
        ]

        if use_tiling:
            cmd.append("--tiling")

        try:
            result = subprocess.run(
                cmd,
                cwd=self.deepbump_path,
                capture_output=True,
                text=True,
                timeout=120
            )

            if result.returncode != 0:
                raise RuntimeError(f"DeepBump normal map error: {result.stderr}")

            if not os.path.exists(normal_map_path):
                raise RuntimeError("Normal map no fue generado")

            logger.info(f"Normal map generado: {os.path.getsize(normal_map_path)} bytes")
            return normal_map_path

        except subprocess.TimeoutExpired:
            raise RuntimeError("DeepBump normal map timeout")

    async def _generate_height_map(self, normal_map_path: str, temp_dir: str) -> str:
        """Genera height map desde normal map usando DeepBump."""
        height_map_path = os.path.join(temp_dir, "height_map.png")

        cmd = [
            "python3", self.deepbump_cli,
            normal_map_path,
            height_map_path,
            "normals_to_height"
        ]

        try:
            result = subprocess.run(
                cmd,
                cwd=self.deepbump_path,
                capture_output=True,
                text=True,
                timeout=120
            )

            if result.returncode != 0:
                raise RuntimeError(f"DeepBump height map error: {result.stderr}")

            if not os.path.exists(height_map_path):
                raise RuntimeError("Height map no fue generado")

            logger.info(f"Height map generado: {os.path.getsize(height_map_path)} bytes")
            return height_map_path

        except subprocess.TimeoutExpired:
            raise RuntimeError("DeepBump height map timeout")

    def _get_file_sizes(self, file_paths: List[Optional[str]]) -> Dict[str, int]:
        """Obtiene tamaños de archivos."""
        sizes = {}
        for path in file_paths:
            if path and os.path.exists(path):
                sizes[os.path.basename(path)] = os.path.getsize(path)
        return sizes

    async def quick_test(self, image_path: str, model_path: str) -> Dict[str, Any]:
        """Test rápido del pipeline con configuración básica."""
        return await self.process_model_with_displacement(
            model_path=model_path,
            reference_image=image_path,
            displacement_strength=0.03,  # Suave
            subdivision_levels=1,        # Rápido
            use_tiling=False,           # Simple
            cleanup_intermediates=True  # Limpio
        )

    def list_available_models(self, base_dir: str = "/tmp") -> List[Dict[str, Any]]:
        """Lista modelos GLB disponibles para testing."""
        models = []

        # Buscar archivos GLB en directorios gabimore
        for item in os.listdir(base_dir):
            if item.startswith("gabimore_"):
                dir_path = os.path.join(base_dir, item)
                if os.path.isdir(dir_path):
                    glb_path = os.path.join(dir_path, "model.glb")
                    if os.path.exists(glb_path):
                        models.append({
                            "dir": item,
                            "glb_path": glb_path,
                            "size_mb": round(os.path.getsize(glb_path) / 1024 / 1024, 1),
                            "modified": os.path.getmtime(glb_path)
                        })

        # Ordenar por fecha de modificación (más recientes primero)
        models.sort(key=lambda x: x["modified"], reverse=True)

        return models

# Instancia global para uso en endpoints
displacement_pipeline = None

def get_displacement_pipeline():
    """Factory function para obtener instancia del pipeline."""
    global displacement_pipeline
    if displacement_pipeline is None:
        displacement_pipeline = DisplacementPipeline()
    return displacement_pipeline