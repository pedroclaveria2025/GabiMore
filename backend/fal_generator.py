"""
Generador Era3D (multi-view) + Hunyuan3D v3.1 Pro (3D reconstruction) via fal.ai.
Reemplaza el sistema anterior de generar vistas con GPT Image + validación con Claude Vision.

Flujo:
    image_url → Era3D → 6 vistas consistentes (color + normal maps)
    6 vistas → Hunyuan3D v3.1 Pro → GLB con PBR
"""
import os
import base64
import logging
import asyncio
from typing import Optional, List, Dict, Any
import fal_client
import httpx

logger = logging.getLogger(__name__)


def _ensure_key():
    """Verifica que FAL_KEY está configurada."""
    key = os.getenv("FAL_KEY")
    if not key or key == "PLACEHOLDER_REPLACE_ME":
        raise ValueError("FAL_KEY no configurada en .env. Añádela manualmente.")
    os.environ["FAL_KEY"] = key  # fal_client lee de env var
    return key


async def _image_url_to_data_uri(url: str) -> str:
    """Convierte una URL (localhost o pública) a data URI base64."""
    # Si es localhost, leer desde disco
    if "localhost" in url or "127.0.0.1" in url:
        parts = url.split("/api/download/")
        if len(parts) == 2:
            file_path = f"/tmp/gabimore_{parts[1]}"
            if os.path.exists(file_path):
                with open(file_path, "rb") as f:
                    b64 = base64.b64encode(f.read()).decode("utf-8")
                ext = file_path.lower().split('.')[-1]
                mime = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png"}.get(ext, "image/png")
                return f"data:{mime};base64,{b64}"

    # Si es URL pública, descargar y convertir
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.get(url)
        resp.raise_for_status()
        b64 = base64.b64encode(resp.content).decode("utf-8")
        content_type = resp.headers.get("content-type", "image/png")
        return f"data:{content_type};base64,{b64}"


async def generate_multiview_era3d(
    image_url: str,
    cfg: float = 4.0,
    steps: int = 40,
    crop_size: int = 400,
    background_removal: bool = True,
) -> Dict[str, Any]:
    """
    Genera 6 vistas consistentes (color + normal maps) usando Era3D.

    Args:
        image_url: URL de la imagen de referencia (localhost o pública)
        cfg: Classifier-free guidance scale (default 4)
        steps: Inference steps (default 40)
        crop_size: Tamaño de crop para auto-centrado (default 400)
        background_removal: Si quitar fondo automáticamente (default True)

    Returns:
        {
            "color_views": [url, url, url, url, url, url],  # 6 vistas a color
            "normal_views": [url, url, url, url, url, url],  # 6 normal maps
            "view_names": ["front", "front_right", "right", "back", "left", "front_left"],
        }
    """
    _ensure_key()

    # Era3D acepta URLs directas o data URIs
    # Si es localhost, convertir a data URI
    if "localhost" in image_url or "127.0.0.1" in image_url:
        input_image = await _image_url_to_data_uri(image_url)
    else:
        input_image = image_url

    logger.info(f"Era3D generando multi-view: cfg={cfg}, steps={steps}")

    # fal_client.subscribe es sync pero lanza polling automáticamente
    # Lo envolvemos en run_in_executor para no bloquear
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(
        None,
        lambda: fal_client.subscribe(
            "fal-ai/era-3d",
            arguments={
                "image_url": input_image,
                "cfg": cfg,
                "steps": steps,
                "crop_size": crop_size,
                "background_removal": background_removal,
            },
            with_logs=False,
        )
    )

    color_views = [img["url"] for img in result.get("images", [])]
    normal_views = [img["url"] for img in result.get("normal_images", [])]

    # Era3D devuelve las vistas en este orden (azimuths relativos al front)
    view_names = ["front", "front_right", "right", "back", "left", "front_left"]

    logger.info(f"Era3D generó {len(color_views)} vistas color + {len(normal_views)} normals")

    return {
        "color_views": color_views,
        "normal_views": normal_views,
        "view_names": view_names,
    }


async def generate_3d_hunyuan_pro(
    front_url: str,
    back_url: Optional[str] = None,
    left_url: Optional[str] = None,
    right_url: Optional[str] = None,
    prompt: str = "",
    face_count: int = 100000,
    enable_pbr: bool = True,
) -> Dict[str, Any]:
    """
    Genera modelo 3D con Hunyuan3D v3.1 Pro usando múltiples vistas.

    Args:
        front_url: Vista frontal (obligatoria)
        back_url: Vista trasera (opcional)
        left_url: Vista izquierda (opcional)
        right_url: Vista derecha (opcional)
        prompt: Descripción textual opcional
        face_count: Target polygons (100K default)
        enable_pbr: PBR materials (default True)

    Returns:
        {
            "glb_url": str,  # URL del GLB generado
            "preview_url": str,  # Thumbnail preview
            "task_id": str,
        }
    """
    _ensure_key()

    arguments = {
        "input_image_url": front_url,
        "generate_type": "Normal",
        "enable_pbr": enable_pbr,
        "face_count": face_count,
    }

    if back_url:
        arguments["back_image_url"] = back_url
    if left_url:
        arguments["left_image_url"] = left_url
    if right_url:
        arguments["right_image_url"] = right_url
    if prompt:
        arguments["prompt"] = prompt[:500]

    logger.info(f"Hunyuan3D v3.1 Pro: PBR={enable_pbr}, faces={face_count}, views={sum(1 for v in [front_url, back_url, left_url, right_url] if v)}")

    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(
        None,
        lambda: fal_client.subscribe(
            "fal-ai/hunyuan-3d/v3.1/pro/image-to-3d",
            arguments=arguments,
            with_logs=False,
        )
    )

    glb_url = result.get("model_glb", {}).get("url") if isinstance(result.get("model_glb"), dict) else result.get("model_glb")
    preview_url = result.get("preview_image", {}).get("url") if isinstance(result.get("preview_image"), dict) else result.get("preview_image", "")

    logger.info(f"Hunyuan3D GLB generado: {glb_url}")

    return {
        "glb_url": glb_url,
        "preview_url": preview_url,
        "task_id": result.get("request_id", ""),
    }