"""
Generador de imágenes usando OpenAI GPT Image (gpt-image-1).
Reemplaza a Meshy Nano Banana Pro para mayor calidad y mejor entendimiento de prompts.
"""
import os
import base64
import logging
from typing import Optional
from openai import AsyncOpenAI

logger = logging.getLogger(__name__)

_client: Optional[AsyncOpenAI] = None

def get_client() -> AsyncOpenAI:
    global _client
    if _client is None:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key or api_key == "PLACEHOLDER_REPLACE_ME":
            raise ValueError("OPENAI_API_KEY no configurada en .env")
        _client = AsyncOpenAI(api_key=api_key)
    return _client


async def generate_image(
    prompt: str,
    size: str = "1024x1024",
    quality: str = "high",
) -> bytes:
    """
    Genera una imagen con gpt-image-1 y devuelve los bytes PNG.

    Args:
        prompt: Descripción completa de la imagen (sin límite de caracteres práctico)
        size: "1024x1024", "1536x1024", o "1024x1536"
        quality: "low", "medium", "high", o "auto"

    Returns:
        bytes del PNG generado
    """
    client = get_client()
    logger.info(f"GPT Image generando: prompt={len(prompt)} chars, size={size}, quality={quality}")

    response = await client.images.generate(
        model="gpt-image-1",
        prompt=prompt,
        size=size,
        quality=quality,
        n=1,
    )

    # gpt-image-1 SIEMPRE devuelve base64, no URL
    b64_data = response.data[0].b64_json
    if not b64_data:
        raise ValueError("GPT Image no devolvió datos de imagen")

    image_bytes = base64.b64decode(b64_data)
    logger.info(f"GPT Image generada: {len(image_bytes)} bytes")
    return image_bytes


async def generate_image_and_save(
    prompt: str,
    output_path: str,
    size: str = "1024x1024",
    quality: str = "high",
) -> str:
    """
    Genera una imagen y la guarda en disco. Devuelve el path.
    """
    image_bytes = await generate_image(prompt, size, quality)
    with open(output_path, "wb") as f:
        f.write(image_bytes)
    return output_path


async def edit_image(
    prompt: str,
    reference_image_path: str,
    size: str = "1024x1024",
    quality: str = "high",
) -> bytes:
    """
    Edita una imagen existente usando gpt-image-1 con referencia.
    """
    client = get_client()
    logger.info(f"GPT Image editando: {reference_image_path}")

    with open(reference_image_path, "rb") as img_file:
        response = await client.images.edit(
            model="gpt-image-1",
            image=img_file,
            prompt=prompt,
            size=size,
            quality=quality,
            n=1,
        )

    b64_data = response.data[0].b64_json
    if not b64_data:
        raise ValueError("GPT Image edit no devolvió datos")

    return base64.b64decode(b64_data)


