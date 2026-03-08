"""
text_to_3d_pipeline.py — Pipeline completo: Texto → Imagen → 3D

Flujo:
1. Claude mejora el prompt del usuario
2. Meshy Text-to-Image (Nano Banana Pro) genera imagen multi-view
3. Las vistas multi-ángulo se pasan a Multi-Image-to-3D
4. Se descarga el modelo GLB final

Coste total: ~39 créditos (9 imagen + 30 modelo 3D) + ~$0.005 Claude
"""

import os
import time
import asyncio
import httpx
import logging
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from parent directory
load_dotenv('../.env')

logger = logging.getLogger(__name__)

MESHY_API_BASE = "https://api.meshy.ai/openapi/v1"


class TextTo3DPipeline:
    """Pipeline completo de texto a modelo 3D."""

    def __init__(self):
        self.meshy_key = os.getenv("MESHY_API_KEY", "")
        if not self.meshy_key:
            raise ValueError("MESHY_API_KEY no configurada")
        self.headers = {
            "Authorization": f"Bearer {self.meshy_key}",
            "Content-Type": "application/json",
        }

    async def generate_image(
        self,
        prompt: str,
        ai_model: str = "nano-banana-pro",
        generate_multi_view: bool = True,
    ) -> dict:
        """
        ETAPA 1: Genera imagen(es) con Meshy Text-to-Image.

        Args:
            prompt: Prompt mejorado por Claude (en inglés, optimizado)
            ai_model: "nano-banana" (3 cr) o "nano-banana-pro" (9 cr)
            generate_multi_view: True genera múltiples ángulos (recomendado)

        Returns:
            {"task_id": str, "image_urls": [str, ...]}
        """
        logger.info(f"=== Generando imagen con {ai_model} ===")
        logger.info(f"Multi-view: {generate_multi_view}")
        logger.info(f"Prompt: {prompt[:100]}...")

        payload = {
            "ai_model": ai_model,
            "prompt": prompt,
            "generate_multi_view": generate_multi_view,
        }

        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                f"{MESHY_API_BASE}/text-to-image",
                headers=self.headers,
                json=payload,
            )

        if response.status_code not in [200, 202]:
            raise RuntimeError(
                f"Meshy Text-to-Image error ({response.status_code}): {response.text}"
            )

        task_id = response.json()["result"]
        logger.info(f"Text-to-Image task creado: {task_id}")

        # Polling hasta completar
        task = await self._poll_task(
            f"{MESHY_API_BASE}/text-to-image/{task_id}",
            max_wait=120.0,
        )

        image_urls = task.get("image_urls", [])
        logger.info(f"Imágenes generadas: {len(image_urls)} URLs")

        return {
            "task_id": task_id,
            "image_urls": image_urls,
        }

    async def generate_3d_from_images(
        self,
        image_urls: list,
        quality: str = "best",
        texture_prompt: str = "",
    ) -> dict:
        """
        ETAPA 2: Genera modelo 3D desde las imágenes generadas.

        Si hay 1 imagen → usa /image-to-3d
        Si hay 2-4 imágenes → usa /multi-image-to-3d (mejor calidad)

        Args:
            image_urls: URLs públicas de las imágenes (de Meshy Text-to-Image)
            quality: "best" o "standard"
            texture_prompt: Prompt adicional para guiar texturas

        Returns:
            {"task_id": str, "model_urls": dict, "texture_urls": list}
        """
        from quality_presets import get_preset
        preset = get_preset(quality)

        num_images = len(image_urls)
        logger.info(f"=== Generando 3D desde {num_images} imagen(es), calidad: {quality} ===")

        if num_images >= 2:
            # Multi-Image to 3D (mejor calidad)
            endpoint = f"{MESHY_API_BASE}/multi-image-to-3d"
            poll_endpoint_base = f"{MESHY_API_BASE}/multi-image-to-3d"
            payload = {
                "image_urls": image_urls[:4],  # Máximo 4
                "enable_pbr": preset["enable_pbr"],
                "should_texture": preset["should_texture"],
                "should_remesh": preset["should_remesh"],
                "target_polycount": preset["target_polycount"],
                "topology": preset["topology"],
                "ai_model": preset["ai_model"],
                "symmetry_mode": preset["symmetry_mode"],
            }
        else:
            # Single Image to 3D
            endpoint = f"{MESHY_API_BASE}/image-to-3d"
            poll_endpoint_base = f"{MESHY_API_BASE}/image-to-3d"
            payload = {
                "image_url": image_urls[0],
                "enable_pbr": preset["enable_pbr"],
                "should_texture": preset["should_texture"],
                "should_remesh": preset["should_remesh"],
                "target_polycount": preset["target_polycount"],
                "topology": preset["topology"],
                "ai_model": preset["ai_model"],
                "symmetry_mode": preset["symmetry_mode"],
            }

        if texture_prompt:
            payload["texture_prompt"] = texture_prompt[:600]

        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                endpoint,
                headers=self.headers,
                json=payload,
            )

        if response.status_code not in [200, 202]:
            raise RuntimeError(
                f"Meshy 3D error ({response.status_code}): {response.text}"
            )

        task_id = response.json()["result"]
        logger.info(f"3D task creado: {task_id}")

        # Polling hasta completar (aumentado timeout para multi-image tasks)
        max_wait_time = 600.0 if num_images >= 2 else 300.0
        task = await self._poll_task(
            f"{poll_endpoint_base}/{task_id}",
            max_wait=max_wait_time,
        )

        return {
            "task_id": task_id,
            "model_urls": task.get("model_urls", {}),
            "texture_urls": task.get("texture_urls", []),
            "thumbnail_url": task.get("thumbnail_url", ""),
        }

    async def download_models(
        self,
        model_urls: dict,
        output_dir: str,
    ) -> dict:
        """
        ETAPA 3: Descarga los archivos del modelo 3D.
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        downloaded = {}
        formats = ["glb", "fbx", "obj", "usdz", "stl"]

        async with httpx.AsyncClient(timeout=120.0) as client:
            for fmt in formats:
                url = model_urls.get(fmt)
                if not url:
                    continue

                file_path = output_path / f"model.{fmt}"
                response = await client.get(url)
                if response.status_code == 200:
                    with open(file_path, "wb") as f:
                        f.write(response.content)
                    downloaded[fmt] = str(file_path)
                    logger.info(f"Descargado {fmt}: {len(response.content)} bytes")

        return downloaded

    async def run(
        self,
        enhanced_prompt: str,
        output_dir: str,
        quality: str = "best",
        texture_prompt: str = "",
        progress_callback=None,
    ) -> dict:
        """
        Pipeline completo: prompt → imagen multi-view → modelo 3D.

        Args:
            enhanced_prompt: Prompt ya mejorado por Claude
            output_dir: Directorio para guardar archivos
            quality: "best" o "standard"
            texture_prompt: Prompt adicional para texturas
            progress_callback: Función(progress_pct, status_text)

        Returns:
            {
                "enhanced_prompt": str,
                "image_urls": [str],
                "model_files": {"glb": path, ...},
                "thumbnail_url": str,
                "task_ids": {"image": str, "model": str},
            }
        """
        # Etapa 1: Generar imagen multi-view
        if progress_callback:
            progress_callback(10, "Generando imagen con Nano Banana Pro...")

        image_result = await self.generate_image(
            prompt=enhanced_prompt,
            ai_model="nano-banana-pro",
            generate_multi_view=True,
        )

        if not image_result["image_urls"]:
            raise RuntimeError("Nano Banana no generó ninguna imagen")

        # Etapa 2: Generar modelo 3D
        if progress_callback:
            progress_callback(40, "Generando modelo 3D desde las vistas...")

        model_result = await self.generate_3d_from_images(
            image_urls=image_result["image_urls"],
            quality=quality,
            texture_prompt=texture_prompt,
        )

        # Etapa 3: Descargar archivos
        if progress_callback:
            progress_callback(85, "Descargando modelo 3D...")

        downloaded = await self.download_models(
            model_urls=model_result["model_urls"],
            output_dir=output_dir,
        )

        if progress_callback:
            progress_callback(100, "Modelo 3D generado correctamente")

        return {
            "enhanced_prompt": enhanced_prompt,
            "image_urls": image_result["image_urls"],
            "model_files": downloaded,
            "thumbnail_url": model_result.get("thumbnail_url", ""),
            "task_ids": {
                "image": image_result["task_id"],
                "model": model_result["task_id"],
            },
        }

    async def _poll_task(
        self,
        url: str,
        poll_interval: float = 5.0,
        max_wait: float = 300.0,
    ) -> dict:
        """Polling genérico para cualquier task de Meshy."""
        start = time.time()
        async with httpx.AsyncClient(timeout=30.0) as client:
            while True:
                if time.time() - start > max_wait:
                    raise TimeoutError(f"Task no completó en {max_wait}s: {url}")

                resp = await client.get(url, headers=self.headers)
                resp.raise_for_status()
                task = resp.json()

                status = task.get("status", "UNKNOWN")
                progress = task.get("progress", 0)
                logger.info(f"Poll: status={status}, progress={progress}%")

                if status == "SUCCEEDED":
                    return task
                if status in ("FAILED", "EXPIRED"):
                    error = task.get("task_error", {})
                    raise RuntimeError(f"Task falló: {error}")

                await asyncio.sleep(poll_interval)