"""
Helpers compartidos para los endpoints de generación 3D.
Reduce duplicación de job management, descargas HTTP, y generación de URLs públicas.
"""
import os
import uuid
import logging
import httpx
from typing import Optional, Dict, Any

logger = logging.getLogger(__name__)

# Base URL para URLs públicas (puedes moverla a .env si quieres flexibilidad)
PUBLIC_BASE_URL = os.getenv("PUBLIC_BASE_URL", "http://localhost:8000")


def create_job_directory(job_id: Optional[str] = None) -> tuple[str, str]:
    """
    Crea un directorio temporal para un job y devuelve (job_id, job_dir).

    Args:
        job_id: ID opcional, si no se provee se genera uno nuevo

    Returns:
        (job_id, job_dir_path)
    """
    if not job_id:
        job_id = uuid.uuid4().hex[:12]

    job_dir = f"/tmp/gabimore_{job_id}"
    os.makedirs(job_dir, exist_ok=True)
    return job_id, job_dir


async def download_to_file(url: str, file_path: str, timeout: float = 180.0) -> int:
    """
    Descarga un archivo remoto y lo guarda en disco.

    Args:
        url: URL a descargar
        file_path: Path local donde guardar
        timeout: Timeout en segundos

    Returns:
        Tamaño del archivo en bytes

    Raises:
        httpx.HTTPError si la descarga falla
    """
    async with httpx.AsyncClient(timeout=timeout) as client:
        resp = await client.get(url)
        resp.raise_for_status()
        with open(file_path, "wb") as f:
            f.write(resp.content)
    return os.path.getsize(file_path)


def build_download_url(job_id: str, filename: str = "model.glb") -> str:
    """
    Construye la URL pública para descargar un archivo generado.

    Args:
        job_id: ID del job
        filename: Nombre del archivo (default: model.glb)

    Returns:
        URL pública tipo http://localhost:8000/api/download/{job_id}/{filename}
    """
    return f"{PUBLIC_BASE_URL}/api/download/{job_id}/{filename}"


async def save_model_from_url(
    remote_url: str,
    job_id: Optional[str] = None,
    filename: str = "model.glb",
    timeout: float = 180.0,
) -> Dict[str, Any]:
    """
    Helper todo-en-uno: crea job dir, descarga modelo remoto, devuelve URL pública.
    Combinación de create_job_directory + download_to_file + build_download_url.

    Args:
        remote_url: URL del modelo remoto (fal.ai, tripo, meshy...)
        job_id: ID opcional del job
        filename: Nombre del archivo local
        timeout: Timeout para la descarga

    Returns:
        {
            "job_id": str,
            "job_dir": str,
            "local_path": str,
            "public_url": str,
            "size_bytes": int,
            "size_mb": float,
        }
    """
    job_id, job_dir = create_job_directory(job_id)
    local_path = f"{job_dir}/{filename}"

    logger.info(f"Descargando modelo: {remote_url[:80]}... → {local_path}")
    size_bytes = await download_to_file(remote_url, local_path, timeout=timeout)
    size_mb = size_bytes / (1024 * 1024)

    public_url = build_download_url(job_id, filename)
    logger.info(f"Modelo guardado: {public_url} ({size_mb:.1f} MB)")

    return {
        "job_id": job_id,
        "job_dir": job_dir,
        "local_path": local_path,
        "public_url": public_url,
        "size_bytes": size_bytes,
        "size_mb": size_mb,
    }