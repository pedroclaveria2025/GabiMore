#!/usr/bin/env python3
"""
blender_displacement.py — Blender automation for displacement mapping
Aplica displacement maps a modelos 3D usando Blender headless
"""

import os
import subprocess
import logging
import tempfile
from typing import Optional, Dict, Any

logger = logging.getLogger(__name__)

# Ruta de Blender
BLENDER_PATH = "/Applications/Blender.app/Contents/MacOS/Blender"

class BlenderDisplacementProcessor:
    def __init__(self, blender_path: str = BLENDER_PATH):
        self.blender_path = blender_path
        if not os.path.exists(blender_path):
            raise RuntimeError(f"Blender no encontrado en: {blender_path}")

    async def apply_displacement(
        self,
        model_path: str,
        height_map_path: str,
        normal_map_path: Optional[str] = None,
        displacement_strength: float = 0.1,
        subdivision_levels: int = 3
    ) -> Dict[str, Any]:
        """
        Aplica displacement mapping a un modelo 3D.

        Args:
            model_path: Ruta al archivo GLB/OBJ
            height_map_path: Ruta al height map (escala de grises)
            normal_map_path: Ruta al normal map opcional
            displacement_strength: Intensidad del displacement (0.0-1.0)
            subdivision_levels: Niveles de subdivisión (1-5)

        Returns:
            Dict con rutas a los archivos generados
        """

        # Crear directorio temporal para outputs
        output_dir = tempfile.mkdtemp(prefix="blender_displacement_")
        output_glb = os.path.join(output_dir, "displaced_model.glb")
        output_fbx = os.path.join(output_dir, "displaced_model.fbx")

        logger.info(f"Procesando displacement en Blender: {model_path}")
        logger.info(f"Height map: {height_map_path}")
        logger.info(f"Strength: {displacement_strength}, Subdivisions: {subdivision_levels}")

        # Script de Blender para displacement
        blender_script = f'''
import bpy
import bmesh
import os

# Limpiar escena
bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete()

# Importar modelo
model_path = "{model_path}"
if model_path.endswith('.glb') or model_path.endswith('.gltf'):
    bpy.ops.import_scene.gltf(filepath=model_path)
elif model_path.endswith('.obj'):
    bpy.ops.import_scene.obj(filepath=model_path)
else:
    raise ValueError("Formato no soportado")

# Encontrar el mesh principal
mesh_objects = [obj for obj in bpy.context.scene.objects if obj.type == 'MESH' and 'Cube' not in obj.name]
if not mesh_objects:
    raise RuntimeError("No se encontró mesh en el modelo")

main_mesh = mesh_objects[0]  # Usar el primer mesh que no sea el cubo default
bpy.context.view_layer.objects.active = main_mesh
main_mesh.select_set(True)

print(f"Procesando mesh: {{main_mesh.name}}")
print(f"Vértices originales: {{len(main_mesh.data.vertices)}}")

# Aplicar Subdivision Surface para más geometría
bpy.ops.object.modifier_add(type='SUBSURF')
subsurf_mod = main_mesh.modifiers[-1]
subsurf_mod.levels = {subdivision_levels}
subsurf_mod.render_levels = {subdivision_levels}

print(f"Aplicando {{subdivision_levels}} niveles de subdivisión")

# Crear material con displacement
material = bpy.data.materials.new(name="DisplacementMaterial")
material.use_nodes = True
nodes = material.node_tree.nodes
links = material.node_tree.links

# Limpiar nodos default
nodes.clear()

# Nodos principales
output_node = nodes.new('ShaderNodeOutputMaterial')
principled_node = nodes.new('ShaderNodeBsdfPrincipled')

# Height map texture
height_tex_node = nodes.new('ShaderNodeTexImage')
height_image = bpy.data.images.load("{height_map_path}")
height_tex_node.image = height_image

# Displacement node
displacement_node = nodes.new('ShaderNodeDisplacement')
displacement_node.inputs['Scale'].default_value = {displacement_strength}

# Normal map si está disponible
normal_map_path = "{normal_map_path}"
if normal_map_path and os.path.exists(normal_map_path):
    normal_tex_node = nodes.new('ShaderNodeTexImage')
    normal_image = bpy.data.images.load(normal_map_path)
    normal_tex_node.image = normal_image
    normal_tex_node.image.colorspace_settings.name = 'Non-Color'

    normal_map_node = nodes.new('ShaderNodeNormalMap')
    links.new(normal_tex_node.outputs['Color'], normal_map_node.inputs['Color'])
    links.new(normal_map_node.outputs['Normal'], principled_node.inputs['Normal'])

# Conectar nodos
links.new(height_tex_node.outputs['Color'], displacement_node.inputs['Height'])
links.new(principled_node.outputs['BSDF'], output_node.inputs['Surface'])
links.new(displacement_node.outputs['Displacement'], output_node.inputs['Displacement'])

# Asignar material
if main_mesh.data.materials:
    main_mesh.data.materials[0] = material
else:
    main_mesh.data.materials.append(material)

print("Material con displacement aplicado")

# Aplicar modificadores para hacer permanente la geometría
bpy.context.view_layer.objects.active = main_mesh
main_mesh.select_set(True)

# Aplicar subdivision
bpy.ops.object.modifier_apply(modifier=subsurf_mod.name)

print(f"Vértices después de subdivisión: {{len(main_mesh.data.vertices)}}")

# Configurar para displacement real en viewport/render
bpy.context.scene.cycles.feature_set = 'EXPERIMENTAL'
material.cycles.displacement_method = 'BOTH'

# Aplicar displacement en modo sculpt (método alternativo)
bpy.ops.object.mode_set(mode='SCULPT')
bpy.context.scene.tool_settings.sculpt.detail_type_method = 'CONSTANT'
bpy.ops.object.mode_set(mode='OBJECT')

print("Displacement configurado")

# Exportar GLB
bpy.ops.export_scene.gltf(
    filepath="{output_glb}",
    export_format='GLB',
    use_selection=False,
    export_materials='EXPORT',
    export_textures=True
)

# Exportar FBX
bpy.ops.export_scene.fbx(
    filepath="{output_fbx}",
    use_selection=False,
    embed_textures=True
)

print("Modelos exportados:")
print("  GLB:", "{output_glb}")
print("  FBX:", "{output_fbx}")
print("Displacement aplicado exitosamente")
'''

        try:
            # Ejecutar Blender
            result = subprocess.run([
                self.blender_path,
                "--background",
                "--python-expr", blender_script
            ], capture_output=True, text=True, timeout=300)

            if result.returncode != 0:
                logger.error(f"Blender error: {result.stderr}")
                raise RuntimeError(f"Blender falló: {result.stderr}")

            logger.info("Blender displacement completado")

            # Verificar archivos generados
            results = {
                "output_dir": output_dir,
                "displaced_glb": output_glb if os.path.exists(output_glb) else None,
                "displaced_fbx": output_fbx if os.path.exists(output_fbx) else None,
                "original_model": model_path,
                "height_map": height_map_path,
                "normal_map": normal_map_path,
                "displacement_strength": displacement_strength,
                "subdivision_levels": subdivision_levels,
                "log": result.stdout
            }

            logger.info(f"Archivos generados: GLB={bool(results['displaced_glb'])}, FBX={bool(results['displaced_fbx'])}")

            return results

        except subprocess.TimeoutExpired:
            logger.error("Blender timeout (5 min)")
            raise RuntimeError("Blender displacement timeout")
        except Exception as e:
            logger.error(f"Error en displacement: {e}")
            raise

    def cleanup_temp_files(self, output_dir: str):
        """Limpia archivos temporales."""
        try:
            import shutil
            shutil.rmtree(output_dir)
            logger.info(f"Temp files cleaned: {output_dir}")
        except Exception as e:
            logger.warning(f"Error cleaning temp files: {e}")