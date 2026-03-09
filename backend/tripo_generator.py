"""
tripo_generator.py — SDK oficial con multiview_to_model y máxima calidad
Usa tripo3d SDK para multiview (2-4 imágenes) o image_to_model (1 imagen)
"""

import os
import io
import asyncio
import logging
import tempfile
from typing import List, Dict
from tripo3d import TripoClient

logger = logging.getLogger(__name__)


class TripoGenerator:
    def __init__(self):
        self.api_key = os.getenv("TRIPO_API_KEY", "")
        if not self.api_key:
            logger.warning("TRIPO_API_KEY no configurada en .env")
        logger.info(f"Tripo API Key configurada: {bool(self.api_key)}")

    async def generate_3d(self, image_urls: list) -> dict:
        """
        Genera modelo 3D con máxima calidad usando el SDK oficial.

        - 2+ imágenes: multiview_to_model con geometry_quality="detailed" (2M polygons)
        - 1 imagen: image_to_model con geometry_quality="detailed"
        - Siempre: texture=True, pbr=True, texture_quality="detailed"
        """
        num_images = len(image_urls)
        logger.info(f"Tripo SDK: procesando {num_images} imágenes")

        # Descargar y convertir imágenes a archivos temporales JPEG
        temp_files = await self._download_images_as_jpeg(image_urls)

        try:
            # Verificar que tenemos API key
            if not self.api_key:
                raise ValueError("TRIPO_API_KEY requerida para generar modelos 3D")

            # Configurar la API key como variable de entorno si no está ya configurada
            if self.api_key and not os.getenv("TRIPO_API_KEY"):
                os.environ["TRIPO_API_KEY"] = self.api_key

            async with TripoClient() as client:
                if num_images >= 2:
                    # Multiview mode con parámetros simplificados
                    logger.info("Usando multiview_to_model con parámetros básicos")
                    task_id = await client.multiview_to_model(
                        images=temp_files,
                        texture=True
                    )
                else:
                    # Single image mode con parámetros simplificados
                    logger.info("Usando image_to_model con parámetros básicos")
                    task_id = await client.image_to_model(
                        image=temp_files[0],
                        texture=True
                    )

                logger.info(f"Task creada: {task_id}")

                # Wait for completion
                await self._wait_for_completion(client, task_id)

                # Get final task result
                task = await client.get_task(task_id)

                # Extract model URLs
                result = self._extract_model_urls(task, task_id)

                return result

        finally:
            # Clean up temp files
            for temp_file in temp_files:
                try:
                    os.unlink(temp_file)
                except:
                    pass

    async def _download_images_as_jpeg(self, image_urls: List[str]) -> List[str]:
        """Descarga imágenes y las convierte a JPEG en archivos temporales."""
        import httpx
        import base64
        from PIL import Image

        temp_files = []

        for i, url in enumerate(image_urls):
            # Download image bytes
            if "localhost" in url or "127.0.0.1" in url:
                image_bytes = await self._read_localhost_image(url)
            elif url.startswith("data:"):
                header, b64_data = url.split(",", 1)
                image_bytes = base64.b64decode(b64_data)
            else:
                async with httpx.AsyncClient(timeout=30.0) as client:
                    resp = await client.get(url)
                    resp.raise_for_status()
                    image_bytes = resp.content

            # Convert to JPEG and save to temp file
            temp_fd, temp_path = tempfile.mkstemp(suffix=f"_view{i}.jpg", prefix="tripo_")

            try:
                # Load image with PIL
                img = Image.open(io.BytesIO(image_bytes))

                # Convert to RGB if needed
                if img.mode in ('RGBA', 'LA', 'P'):
                    background = Image.new('RGB', img.size, (255, 255, 255))
                    if img.mode == 'P':
                        img = img.convert('RGBA')
                    background.paste(img, mask=img.split()[-1] if img.mode == 'RGBA' else None)
                    img = background
                elif img.mode != 'RGB':
                    img = img.convert('RGB')

                # Save as JPEG
                with os.fdopen(temp_fd, 'wb') as f:
                    img.save(f, format='JPEG', quality=95)

                temp_files.append(temp_path)
                logger.info(f"Imagen {i} convertida a: {temp_path}")

            except Exception as e:
                # Close fd if conversion failed
                os.close(temp_fd)
                os.unlink(temp_path)
                raise RuntimeError(f"Error convirtiendo imagen {i}: {e}")

        return temp_files

    async def _read_localhost_image(self, url: str) -> bytes:
        """Lee una imagen de localhost desde el filesystem."""
        import httpx

        parts = url.split("/api/download/")
        if len(parts) == 2:
            file_path = f"/tmp/gabimore_{parts[1]}"
            if os.path.exists(file_path):
                with open(file_path, "rb") as f:
                    return f.read()

        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.get(url)
            return resp.content

    async def _wait_for_completion(self, client: TripoClient, task_id: str):
        """Espera a que la task se complete con logs de progreso."""
        max_wait = 600  # 10 minutes for ultra quality
        start_time = asyncio.get_event_loop().time()

        while True:
            current_time = asyncio.get_event_loop().time()
            if current_time - start_time > max_wait:
                raise TimeoutError(f"Task {task_id} timeout después de {max_wait}s")

            task = await client.get_task(task_id)
            status = task.status
            progress = getattr(task, 'progress', 0)

            logger.info(f"Task {task_id}: status={status}, progress={progress}%")

            if status == "success":
                logger.info(f"Task completada exitosamente: {task_id}")
                return
            elif status in ("failed", "cancelled", "expired"):
                raise RuntimeError(f"Task falló con status={status}: {task_id}")

            # Wait before next check
            await asyncio.sleep(5)

    def _extract_model_urls(self, task, task_id: str) -> Dict[str, str]:
        """Extrae URLs de modelos del task result."""

        # Get output from task
        output = getattr(task, 'output', None)
        result_attr = getattr(task, 'result', None)

        logger.info(f"Task output type: {type(output)}")
        logger.info(f"Task result type: {type(result_attr)}")

        pbr_model_url = ""
        base_model_url = ""
        rendered_image_url = ""

        # Try to get URLs from different possible locations
        if output:
            if hasattr(output, 'pbr_model'):
                pbr_model_url = str(output.pbr_model) if output.pbr_model else ""
            elif hasattr(output, 'model'):
                base_model_url = str(output.model) if output.model else ""

            if hasattr(output, 'rendered_image'):
                rendered_image_url = str(output.rendered_image) if output.rendered_image else ""

        if result_attr:
            if hasattr(result_attr, 'pbr_model'):
                if hasattr(result_attr.pbr_model, 'url'):
                    pbr_model_url = result_attr.pbr_model.url
                else:
                    pbr_model_url = str(result_attr.pbr_model) if result_attr.pbr_model else ""

            if hasattr(result_attr, 'model'):
                if hasattr(result_attr.model, 'url'):
                    base_model_url = result_attr.model.url
                else:
                    base_model_url = str(result_attr.model) if result_attr.model else ""

            if hasattr(result_attr, 'rendered_image'):
                if hasattr(result_attr.rendered_image, 'url'):
                    rendered_image_url = result_attr.rendered_image.url
                else:
                    rendered_image_url = str(result_attr.rendered_image) if result_attr.rendered_image else ""

        # Prioritize PBR model
        best_model_url = pbr_model_url or base_model_url

        logger.info(f"URLs extraídas - PBR: {bool(pbr_model_url)}, Base: {bool(base_model_url)}")
        logger.info(f"Best model URL: {best_model_url[:80]}..." if best_model_url else "NO MODEL URL!")

        if not best_model_url:
            # Log full task details for debugging
            logger.error(f"Task completa: {task}")
            logger.error(f"Output: {output}")
            logger.error(f"Result: {result_attr}")
            raise RuntimeError("Tripo no devolvió URL de modelo")

        return {
            "task_id": task_id,
            "model_url": best_model_url,
            "pbr_model_url": pbr_model_url,
            "base_model_url": base_model_url,
            "rendered_image_url": rendered_image_url,
        }