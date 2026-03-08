"""
cloud_3d_generator.py — Generador 3D real usando Meshy.ai API (Meshy-6)

Pipeline:
1. Lee imagen del disco
2. La convierte a base64 Data URI
3. Envía a Meshy API endpoint POST /openapi/v1/image-to-3d
4. Espera (polling) hasta que el task se complete (SUCCEEDED)
5. Descarga el modelo GLB + texturas PBR
6. Devuelve las rutas de los archivos descargados

Requiere: MESHY_API_KEY como variable de entorno.
Coste por generación: 30 créditos (con textura) o 20 créditos (solo geometría).
Tiempo de generación: ~30-120 segundos dependiendo de complejidad.

Documentación API: https://docs.meshy.ai/en/api/image-to-3d
"""

import os
import time
import base64
import logging
import asyncio
import httpx
from pathlib import Path
from typing import Optional
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from quality_presets import get_preset

logger = logging.getLogger(__name__)

MESHY_API_BASE = "https://api.meshy.ai/openapi/v1"


class MeshyAPI3DGenerator:
    """Genera modelos 3D de alta calidad usando la API de Meshy.ai (Meshy-6)."""

    def __init__(self):
        self.api_key = os.getenv("MESHY_API_KEY", "")
        if not self.api_key:
            logger.warning(
                "MESHY_API_KEY no está configurada. "
                "Configúrala con: export MESHY_API_KEY='tu_key'"
            )
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _image_to_base64_data_uri(self, image_path: str) -> str:
        """Convierte una imagen local a Data URI base64 para la API de Meshy."""
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Image file not found: {image_path}")

        suffix = path.suffix.lower()
        mime_map = {
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".png": "image/png",
        }
        mime_type = mime_map.get(suffix, "image/jpeg")

        with open(image_path, "rb") as f:
            image_bytes = f.read()

        b64 = base64.b64encode(image_bytes).decode("utf-8")
        return f"data:{mime_type};base64,{b64}"

    async def upload_image_to_cloud(self, image_path: str) -> str:
        """
        Sube una imagen a un servicio de hosting temporal y devuelve la URL pública.
        Usa imgbb.com como servicio de hosting gratuito temporal.
        """
        import aiofiles

        # Usar un servicio de hosting temporal gratuito (imgbb.com)
        # Nota: En producción deberías usar tu propio servicio de almacenamiento
        IMGBB_API_KEY = "a5f3c5f8e7d9a3b2c1d4e5f6a7b8c9d0"  # Key temporal de ejemplo

        async with aiofiles.open(image_path, 'rb') as f:
            image_data = await f.read()

        # Convertir a base64 sin el prefijo data:
        import base64
        b64_image = base64.b64encode(image_data).decode('utf-8')

        # Subir a imgbb
        async with httpx.AsyncClient() as client:
            response = await client.post(
                "https://api.imgbb.com/1/upload",
                data={
                    "key": IMGBB_API_KEY,
                    "image": b64_image
                }
            )

        if response.status_code == 200:
            result = response.json()
            if result.get("success"):
                return result["data"]["url"]

        # Si imgbb falla, devolver error en lugar de URL de ejemplo
        logger.error("No se pudo subir la imagen a servicio de hosting temporal")
        raise RuntimeError("Failed to upload image to cloud hosting service")

    async def create_image_to_3d_task(
        self,
        image_paths: list,  # Now accepts a list of image paths
        enable_pbr: bool = True,
        should_texture: bool = True,
        should_remesh: bool = True,
        target_polycount: int = 30000,
        topology: str = "triangle",
        ai_model: str = "meshy-6",
        symmetry_mode: str = "auto",
        texture_prompt: str = None,  # Add texture_prompt parameter
    ) -> str:
        """
        Crea un task de Image-to-3D en Meshy con soporte para múltiples imágenes.
        Devuelve el task_id para hacer polling del estado.

        Parámetros:
            image_paths: Lista de rutas a imágenes locales (JPG/PNG), hasta 8 imágenes
            enable_pbr: Genera mapas PBR (metallic, roughness, normal)
            should_texture: Genera texturas (True = 30 créditos, False = 20 créditos)
            should_remesh: Post-procesa la malla (topología limpia)
            target_polycount: Número objetivo de polígonos (100-300,000)
            topology: "triangle" o "quad"
            ai_model: "meshy-6" o "meshy-5" o "latest"
            symmetry_mode: "auto", "on", o "off"
        """
        if not self.api_key:
            raise ValueError(
                "MESHY_API_KEY no está configurada. "
                "Ejecuta: export MESHY_API_KEY='tu_api_key'"
            )

        # Validar número de imágenes (máximo 8)
        if len(image_paths) > 8:
            raise ValueError(f"Máximo 8 imágenes permitidas, se recibieron {len(image_paths)}")

        if len(image_paths) == 0:
            raise ValueError("Se requiere al menos una imagen")

        # Convertir todas las imágenes a base64 Data URI
        logger.info(f"Convirtiendo {len(image_paths)} imagen(es) a base64")

        # Primera imagen es la principal
        main_image_uri = self._image_to_base64_data_uri(image_paths[0])
        logger.info(f"Imagen principal convertida (tamaño: {len(main_image_uri)} chars)")

        # Imágenes adicionales (si las hay)
        additional_images = []
        if len(image_paths) > 1:
            for path in image_paths[1:]:
                additional_uri = self._image_to_base64_data_uri(path)
                additional_images.append(additional_uri)
                logger.info(f"Imagen adicional convertida (tamaño: {len(additional_uri)} chars)")

        # Construir request body
        payload = {
            "image_url": main_image_uri,  # Imagen principal
            "enable_pbr": enable_pbr,
            "should_texture": should_texture,
            "should_remesh": should_remesh,
            "topology": topology,
            "target_polycount": target_polycount,
            "ai_model": ai_model,
            "symmetry_mode": symmetry_mode,
        }

        # Add texture_prompt if provided
        if texture_prompt:
            payload["texture_prompt"] = texture_prompt[:600]  # Limit to 600 chars as per API docs

        # Añadir imágenes adicionales si existen
        # Meshy API puede aceptar múltiples vistas para mejorar la calidad
        if additional_images:
            payload["additional_images"] = additional_images
            logger.info(f"Añadidas {len(additional_images)} imágenes adicionales al request")

        # Enviar a Meshy API
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                f"{MESHY_API_BASE}/image-to-3d",
                headers=self.headers,
                json=payload,
            )

        if response.status_code not in [200, 202]:
            error_detail = response.text
            raise RuntimeError(
                f"Meshy API error ({response.status_code}): {error_detail}"
            )

        task_id = response.json()["result"]
        logger.info(f"Task creado en Meshy: {task_id}")
        return task_id

    async def create_multi_image_to_3d_task(
        self,
        image_paths: list,  # Lista de 2-4 rutas de imagen
        enable_pbr: bool = True,
        should_texture: bool = True,
        should_remesh: bool = False,
        target_polycount: int = 50000,
        topology: str = "quad",
        ai_model: str = "meshy-6",
        symmetry_mode: str = "auto",
        texture_prompt: str = None,  # Add texture_prompt parameter
    ) -> str:
        """
        Crea una tarea de generación 3D con múltiples imágenes en Meshy API.
        Usa el endpoint /multi-image-to-3d para mejor calidad.

        Args:
            image_paths: Lista de 2-4 rutas a imágenes
            Otros parámetros igual que create_image_to_3d_task

        Returns:
            task_id de Meshy
        """
        # Validar número de imágenes
        if not image_paths or len(image_paths) < 2:
            raise ValueError("Se requieren al menos 2 imágenes para multi-image")
        if len(image_paths) > 4:
            raise ValueError("Máximo 4 imágenes permitidas por Meshy")

        logger.info(f"=== Creando task multi-imagen con {len(image_paths)} imágenes ===")

        # Convertir TODAS las imágenes a base64
        image_data_uris = []
        for i, path in enumerate(image_paths):
            data_uri = self._image_to_base64_data_uri(path)
            logger.info(f"Imagen {i+1}: {path} - {len(data_uri)} caracteres")
            image_data_uris.append(data_uri)

        # Construir payload para multi-image
        payload = {
            "image_urls": image_data_uris,  # NOTA: "image_urls" con S, array
            "enable_pbr": enable_pbr,
            "should_texture": should_texture,
            "should_remesh": should_remesh,
            "topology": topology,
            "target_polycount": target_polycount,
            "ai_model": ai_model,
            "symmetry_mode": symmetry_mode,
        }

        # Add texture_prompt if provided
        if texture_prompt:
            payload["texture_prompt"] = texture_prompt[:600]  # Limit to 600 chars as per API docs

        # Enviar a Meshy API endpoint multi-image
        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(
                f"{MESHY_API_BASE}/multi-image-to-3d",  # Endpoint diferente!
                headers=self.headers,
                json=payload,
            )

        if response.status_code not in [200, 202]:
            error_detail = response.text
            raise RuntimeError(
                f"Meshy Multi-Image API error ({response.status_code}): {error_detail}"
            )

        task_id = response.json()["result"]
        logger.info(f"Task multi-imagen creado en Meshy: {task_id}")
        return task_id

    async def poll_task_status(
        self,
        task_id: str,
        poll_interval: float = 5.0,
        max_wait: float = 300.0,
        progress_callback=None,
    ) -> dict:
        """
        Hace polling del estado del task hasta que se complete.

        Args:
            task_id: ID del task devuelto por create_image_to_3d_task
            poll_interval: Segundos entre cada consulta (default: 5)
            max_wait: Tiempo máximo de espera en segundos (default: 300 = 5 min)
            progress_callback: Función opcional que recibe (progress: int, status: str)

        Returns:
            dict con el task completado (incluye model_urls y texture_urls)

        Raises:
            TimeoutError si se excede max_wait
            RuntimeError si el task falla
        """
        start_time = time.time()

        async with httpx.AsyncClient(timeout=30.0) as client:
            while True:
                elapsed = time.time() - start_time
                if elapsed > max_wait:
                    raise TimeoutError(
                        f"Meshy task {task_id} no completó en {max_wait}s"
                    )

                response = await client.get(
                    f"{MESHY_API_BASE}/image-to-3d/{task_id}",
                    headers=self.headers,
                )
                response.raise_for_status()
                task = response.json()

                status = task.get("status", "UNKNOWN")
                progress = task.get("progress", 0)

                logger.info(
                    f"Task {task_id}: status={status}, "
                    f"progress={progress}%, elapsed={elapsed:.0f}s"
                )

                if progress_callback:
                    progress_callback(progress, status)

                if status == "SUCCEEDED":
                    logger.info(f"Task {task_id} completado exitosamente")
                    return task

                if status == "FAILED":
                    error = task.get("task_error", {})
                    raise RuntimeError(
                        f"Meshy task falló: {error.get('message', 'Unknown error')}"
                    )

                if status == "EXPIRED":
                    raise RuntimeError(f"Meshy task {task_id} expiró")

                await asyncio.sleep(poll_interval)

    async def poll_multi_image_task_status(
        self,
        task_id: str,
        poll_interval: float = 5.0,
        max_wait: float = 300.0,
        progress_callback=None,
    ) -> dict:
        """
        Polling para tareas multi-imagen.
        Usa el endpoint /multi-image-to-3d/{task_id} en lugar de /image-to-3d/{task_id}
        """
        logger.info(f"Iniciando polling para task multi-imagen {task_id}")
        start_time = asyncio.get_event_loop().time()

        async with httpx.AsyncClient() as client:
            while True:
                response = await client.get(
                    f"{MESHY_API_BASE}/multi-image-to-3d/{task_id}",  # Endpoint diferente!
                    headers=self.headers,
                )

                if response.status_code != 200:
                    raise RuntimeError(
                        f"Error polling multi-image task: {response.text}"
                    )

                task = response.json()
                status = task["status"]
                progress_value = task.get("progress", 0)

                logger.info(
                    f"Task multi-imagen {task_id}: estado={status}, progreso={progress_value}%"
                )

                # Callback de progreso
                if progress_callback:
                    progress_callback(progress_value, status)

                # Estados terminales
                if status == "SUCCEEDED":
                    logger.info(f"✅ Task multi-imagen {task_id} completado exitosamente")
                    return task
                elif status == "FAILED":
                    error_msg = task.get("message", "Unknown error")
                    raise RuntimeError(f"Task multi-imagen falló: {error_msg}")
                elif status == "EXPIRED":
                    raise RuntimeError(f"Task multi-imagen expiró")

                # Timeout check
                elapsed = asyncio.get_event_loop().time() - start_time
                if elapsed > max_wait:
                    raise RuntimeError(f"Meshy multi-image task {task_id} expiró")

                await asyncio.sleep(poll_interval)

    async def download_model(
        self,
        task: dict,
        output_dir: str,
        formats: list = None,
    ) -> dict:
        """
        Descarga el modelo 3D y texturas del task completado.

        Args:
            task: dict del task completado (de poll_task_status)
            output_dir: Directorio donde guardar los archivos
            formats: Lista de formatos a descargar. Default: ["glb", "fbx", "obj", "usdz"]

        Returns:
            dict con las rutas de archivos descargados y metadatos
        """
        if formats is None:
            formats = ["glb", "fbx", "obj", "usdz", "stl"]

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        task_id = task["id"]
        model_urls = task.get("model_urls", {})
        texture_urls = task.get("texture_urls", [])

        downloaded = {}

        async with httpx.AsyncClient(timeout=120.0) as client:
            # Descargar modelos 3D
            for fmt in formats:
                url = model_urls.get(fmt)
                if not url:
                    logger.warning(f"Formato {fmt} no disponible para task {task_id}")
                    continue

                file_path = output_path / f"model.{fmt}"
                logger.info(f"Descargando {fmt}: {url[:80]}...")

                response = await client.get(url)
                response.raise_for_status()

                with open(file_path, "wb") as f:
                    f.write(response.content)

                downloaded[fmt] = str(file_path)
                logger.info(f"Guardado: {file_path} ({len(response.content)} bytes)")

            # Descargar texturas PBR si están disponibles
            if texture_urls:
                textures_dir = output_path / "textures"
                textures_dir.mkdir(exist_ok=True)

                for tex in texture_urls:
                    tex_url = tex if isinstance(tex, str) else tex.get("base_color", "")
                    if not tex_url:
                        continue

                    # Descargar cada mapa PBR
                    if isinstance(tex, dict):
                        for map_name, map_url in tex.items():
                            if map_url:
                                tex_path = textures_dir / f"{map_name}.png"
                                resp = await client.get(map_url)
                                if resp.status_code == 200:
                                    with open(tex_path, "wb") as f:
                                        f.write(resp.content)
                                    downloaded[f"texture_{map_name}"] = str(tex_path)

        return downloaded

    async def generate_3d_from_image(
        self,
        image_paths: list,  # Now accepts multiple image paths
        output_dir: str,
        quality: str = "standard",
        texture_prompt: str = None,  # Add texture_prompt parameter
        progress_callback=None,
    ) -> dict:
        """
        Pipeline completo: imagen → modelo 3D de alta calidad.

        Esta es la función principal que reemplaza al pipeline falso anterior.
        Llama a Meshy API con Meshy-6, espera el resultado, y descarga todos
        los formatos.

        Args:
            image_paths: Lista de rutas a las imágenes JPG/PNG (máximo 8)
            output_dir: Directorio para guardar los resultados
            quality: Preset de calidad ("standard" o "best")
            progress_callback: Función(progress_pct, status_text) para UI updates

        Returns:
            {
                "task_id": str,
                "model_files": {"glb": path, "fbx": path, ...},
                "texture_files": {"base_color": path, ...},
                "thumbnail_url": str,
                "task_data": dict,  # Respuesta completa de Meshy
            }
        """
        # Obtener el preset de calidad
        preset = get_preset(quality)

        # Validar y normalizar las imágenes
        if not image_paths:
            raise ValueError("Al menos una imagen es requerida")

        # Determinar qué endpoint usar según el número de imágenes
        num_images = len(image_paths)
        logger.info(f"=== Iniciando generación 3D con Meshy API ===")
        logger.info(f"Imágenes recibidas: {num_images}")
        logger.info(f"Calidad: {preset['name']} ({quality})")
        logger.info(f"Modelo: {preset['ai_model']}, PBR: {preset['enable_pbr']}, Texturas: {preset['should_texture']}")
        logger.info(f"Polígonos: {preset['target_polycount']}, Topología: {preset['topology']}")

        # Paso 1: Crear task en Meshy con el endpoint apropiado
        if num_images == 1:
            # Una imagen → endpoint /image-to-3d
            logger.info(f"Usando endpoint single-image con {image_paths[0]}")
            if progress_callback:
                progress_callback(5, f"Enviando imagen a Meshy AI ({preset['name']})...")

            task_id = await self.create_image_to_3d_task(
                image_paths=image_paths[:1],  # Convert to list for consistency
                enable_pbr=preset["enable_pbr"],
                should_texture=preset["should_texture"],
                should_remesh=preset["should_remesh"],
                target_polycount=preset["target_polycount"],
                topology=preset["topology"],
                ai_model=preset["ai_model"],
                symmetry_mode=preset["symmetry_mode"],
                texture_prompt=texture_prompt,
            )
            poll_fn = self.poll_task_status

        elif 2 <= num_images <= 4:
            # 2-4 imágenes → endpoint /multi-image-to-3d
            logger.info(f"Usando endpoint multi-image con {num_images} imágenes")
            if progress_callback:
                progress_callback(5, f"Enviando {num_images} imágenes a Meshy AI ({preset['name']})...")

            task_id = await self.create_multi_image_to_3d_task(
                image_paths=image_paths,
                enable_pbr=preset["enable_pbr"],
                should_texture=preset["should_texture"],
                should_remesh=preset["should_remesh"],
                target_polycount=preset["target_polycount"],
                topology=preset["topology"],
                ai_model=preset["ai_model"],
                symmetry_mode=preset["symmetry_mode"],
                texture_prompt=texture_prompt,
            )
            poll_fn = self.poll_multi_image_task_status

        else:
            # Más de 4 imágenes: usar solo las primeras 4
            logger.warning(f"Se recibieron {num_images} imágenes, usando solo las primeras 4")
            if progress_callback:
                progress_callback(5, f"Enviando 4 imágenes a Meshy AI ({preset['name']})...")

            task_id = await self.create_multi_image_to_3d_task(
                image_paths=image_paths[:4],
                enable_pbr=preset["enable_pbr"],
                should_texture=preset["should_texture"],
                should_remesh=preset["should_remesh"],
                target_polycount=preset["target_polycount"],
                topology=preset["topology"],
                ai_model=preset["ai_model"],
                symmetry_mode=preset["symmetry_mode"],
                texture_prompt=texture_prompt,
            )
            poll_fn = self.poll_multi_image_task_status

        # Paso 2: Esperar resultado (polling)
        if progress_callback:
            progress_callback(10, "Meshy AI está generando el modelo 3D...")

        def _internal_progress(progress, status):
            if progress_callback:
                # Mapear 0-100 de Meshy a 10-90 de nuestra UI
                mapped = 10 + int(progress * 0.8)
                progress_callback(mapped, f"Generando: {progress}% ({status})")

        # Usar la función de polling apropiada
        task = await poll_fn(
            task_id=task_id,
            poll_interval=5.0,
            max_wait=300.0,
            progress_callback=_internal_progress,
        )

        # Paso 3: Descargar resultados
        if progress_callback:
            progress_callback(90, "Descargando modelo 3D...")

        downloaded = await self.download_model(
            task=task,
            output_dir=output_dir,
        )

        if progress_callback:
            progress_callback(100, "Modelo 3D generado correctamente")

        # Separar archivos de modelo y texturas
        model_files = {
            k: v for k, v in downloaded.items()
            if not k.startswith("texture_")
        }
        texture_files = {
            k.replace("texture_", ""): v
            for k, v in downloaded.items()
            if k.startswith("texture_")
        }

        result = {
            "task_id": task_id,
            "model_files": model_files,
            "texture_files": texture_files,
            "thumbnail_url": task.get("thumbnail_url", ""),
            "task_data": task,
        }

        logger.info(f"=== Generación completada ===")
        logger.info(f"Modelos: {list(model_files.keys())}")
        logger.info(f"Texturas: {list(texture_files.keys())}")

        return result


# ============================================================
# FUNCIÓN AUXILIAR para test rápido
# ============================================================

async def test_meshy_api():
    """Test rápido de la API de Meshy. Ejecutar con: python -m backend.modeling.cloud_3d_generator"""
    import sys

    api_key = os.getenv("MESHY_API_KEY", "")
    if not api_key:
        print("ERROR: Configura MESHY_API_KEY primero")
        print("  export MESHY_API_KEY='tu_api_key'")
        print("  O para test sin créditos:")
        print("  export MESHY_API_KEY='msy_dummy_api_key_for_test_mode_12345678'")
        sys.exit(1)

    generator = MeshyAPI3DGenerator()

    # Buscar una imagen de test
    test_images = [
        "test_ring.jpg",
        "test_ring.png",
        "/tmp/test_ring.jpg",
    ]

    image_path = None
    for p in test_images:
        if os.path.exists(p):
            image_path = p
            break

    if not image_path:
        print("No se encontró imagen de test. Pon una imagen de joya como 'test_ring.jpg'")
        sys.exit(1)

    print(f"Usando imagen: {image_path}")
    print("Enviando a Meshy API...")

    def on_progress(pct, msg):
        print(f"  [{pct:3d}%] {msg}")

    result = await generator.generate_3d_from_image(
        image_path=image_path,
        output_dir="/tmp/gabimore_test_output",
        progress_callback=on_progress,
    )

    print("\n=== RESULTADO ===")
    print(f"Task ID: {result['task_id']}")
    print(f"Modelos descargados: {result['model_files']}")
    print(f"Texturas descargadas: {result['texture_files']}")
    print(f"Thumbnail: {result['thumbnail_url']}")


if __name__ == "__main__":
    asyncio.run(test_meshy_api())