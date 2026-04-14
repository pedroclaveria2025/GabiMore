#!/usr/bin/env python3
from fastapi import FastAPI, File, UploadFile, HTTPException, WebSocket, WebSocketDisconnect, BackgroundTasks, Form, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
import uvicorn
import os
import uuid
import json
import logging
import base64
from datetime import datetime
import asyncio
import httpx
import time
from dotenv import load_dotenv

# Cargar variables de entorno
load_dotenv('../.env')

from config import settings
from analysis.classifier import JewelryClassifier
from modeling.ring_builder import RingBuilder
from modeling.image_to_3d import ImageTo3DPipeline  # NUEVO
from modeling.cloud_3d_generator import MeshyAPI3DGenerator  # Real Meshy API integration
from export.exporter import ModelExporter
from techsheet.generator import TechSheetGenerator
from websocket_manager import manager
from prompt_enhancer import PromptEnhancer
from text_to_3d_pipeline import TextTo3DPipeline
from tripo_generator import TripoGenerator

logger = logging.getLogger(__name__)

# System prompt para describir imágenes con Claude Vision
DESCRIBE_IMAGE_SYSTEM_PROMPT = """Eres un maestro joyero que describe piezas de joyería con precisión fotográfica para que una IA pueda generar vistas adicionales desde otros ángulos.

REGLAS:
- Responde SOLO con la descripción, sin explicaciones
- Siempre en inglés
- Máximo 550 caracteres
- Describe EXACTAMENTE lo que ves: no inventes ni asumas detalles que no sean visibles

DESCRIBE EN ESTE ORDEN:
1. Tipo de pieza (ring, earrings, pendant, bracelet)
2. Metal: color exacto y acabado que ves ("bright yellow gold mirror polished", "silver-white matte finish")
3. Piedra principal: color, transparencia, forma, posición ("transparent deep red oval stone centered on top")
4. Engaste: tipo visible ("4 rounded prongs", "bezel setting")
5. Forma de la banda/estructura: ("smooth rounded band 2mm wide", "split shank design")
6. Detalles adicionales visibles: pavé, halo, grabados, texturas
7. SIEMPRE terminar con: "clean solid white background, studio lighting, sharp focus, 8K, no text no watermark"

NO DESCRIBAS:
- Quilates específicos (no puedes saberlo desde una foto)
- Ley del metal (18K, 14K) — solo describe el color
- Calidad de la piedra (VS1, G-H) — solo lo visual
- Cosas que no sean visibles en la imagen"""

# System prompt para refinar imágenes con Claude
REFINEMENT_SYSTEM_PROMPT = """Eres un experto en prompt engineering para modificar imágenes de joyería con Meshy Nano Banana Image-to-Image API.

Tu tarea: recibir la descripción de la imagen actual de una joya y los cambios que quiere el usuario, y generar un prompt optimizado para que Meshy Image-to-Image aplique SOLO los cambios pedidos manteniendo todo lo demás idéntico.

REGLAS:
- Responde SOLO con el prompt de modificación, sin explicaciones
- Siempre en inglés
- Máximo 500 caracteres
- El prompt debe describir el RESULTADO FINAL deseado, no las instrucciones de cambio
- Enfatiza explícitamente qué debe MANTENERSE igual y qué debe CAMBIAR
- Usa el formato: "Same [tipo de joya] but with [cambios]. Keep [elementos que no cambian] identical."

VOCABULARIO DE METALES (usa siempre el color físico):
- Oro amarillo: "bright warm yellow gold"
- Oro blanco: "bright silver-white gold"
- Oro rosa: "warm pinkish copper-toned rose gold"
- Platino: "cool grey-white platinum"
- Plata: "bright white silver"

VOCABULARIO DE PIEDRAS (usa siempre la apariencia visual):
- Diamante: "colorless transparent diamond with high brilliance"
- Rubí: "deep vivid red transparent ruby"
- Zafiro: "deep vivid blue transparent sapphire"
- Esmeralda: "rich green transparent emerald with natural inclusions"

EJEMPLO 1:
Imagen actual: "3D product render of a solitaire ring in 18K white gold with round diamond..."
Cambios usuario: "cámbialo a oro rosa con rubí"
Output: "Same solitaire ring design but in 18K rose gold (warm pinkish copper tone) mirror polished, with a deep vivid red transparent oval ruby replacing the diamond. Keep the same prong setting, band profile, and overall proportions identical. Clean white background, studio lighting, sharp focus, 8K"

EJEMPLO 2:
Imagen actual: "3D product render of drop earrings in rose gold with ruby..."
Cambios usuario: "añade un halo de diamantes alrededor del rubí"
Output: "Same drop earrings in 18K rose gold with oval ruby, but add a halo of 12 small round colorless diamonds 1.5mm each surrounding the ruby in micro-pavé setting. Keep the hook, bail, and overall design identical. Clean white background, studio lighting, sharp focus, 8K"

EVITAR:
- No uses "change", "modify", "transform" — describe el resultado final directamente
- No uses palabras abstractas: "elegant", "beautiful", "luxurious"
- No añadas elementos que el usuario no pidió
- No cambies el fondo ni la composición de la imagen"""

app = FastAPI(
    title="GabiMore API",
    description="Sistema de diseño de joyería 3D",
    version="0.1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

classifier = JewelryClassifier()
ring_builder = RingBuilder()
image_pipeline = ImageTo3DPipeline(device="auto")  # NUEVO: Pipeline real de imagen a 3D
meshy_generator = MeshyAPI3DGenerator()  # Real Meshy API integration
exporter = ModelExporter()
techsheet_generator = TechSheetGenerator()

# Inicializar (lazy)
prompt_enhancer = None
text_to_3d_pipeline = None
tripo_generator = None

def get_prompt_enhancer():
    global prompt_enhancer
    if prompt_enhancer is None:
        prompt_enhancer = PromptEnhancer()
    return prompt_enhancer

def get_text_to_3d_pipeline():
    global text_to_3d_pipeline
    if text_to_3d_pipeline is None:
        text_to_3d_pipeline = TextTo3DPipeline()
    return text_to_3d_pipeline

def get_tripo_generator():
    global tripo_generator
    if tripo_generator is None:
        tripo_generator = TripoGenerator()
    return tripo_generator

@app.post("/api/enhance-refinement")
async def enhance_refinement_endpoint(request: dict):
    """
    Mejora descripciones de cambios a una imagen usando Claude.

    Args:
        {
            "current_description": "Descripción de la imagen actual",
            "desired_changes": "Cambios que quiere el usuario"
        }

    Returns:
        {"enhanced_prompt": "Prompt optimizado para Image-to-Image"}
    """
    try:
        current_description = request.get("current_description", "").strip()
        desired_changes = request.get("desired_changes", "").strip()

        if not current_description or not desired_changes:
            raise HTTPException(
                status_code=400,
                detail="Faltan current_description y/o desired_changes"
            )

        # Construir input para Claude
        user_input = f"IMAGEN ACTUAL: {current_description}\n\nCAMBIOS DESEADOS: {desired_changes}"

        # Usar Claude con el sistema específico de refinamiento
        from anthropic import Anthropic
        client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

        message = client.messages.create(
            model="claude-sonnet-4-5-20250929",
            max_tokens=600,
            system=REFINEMENT_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_input}]
        )

        enhanced_prompt = message.content[0].text.strip()

        # Limitar a 500 caracteres
        if len(enhanced_prompt) > 500:
            enhanced_prompt = enhanced_prompt[:497] + "..."

        return {"enhanced_prompt": enhanced_prompt}

    except Exception as e:
        logger.error(f"Error en enhance-refinement: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Store active generation jobs
active_jobs = {}

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "version": "0.1.0",
        "service": "GabiMore API"
    }

class AnalyzeRequest(BaseModel):
    image_path: Optional[str] = None

class AnalyzeResponse(BaseModel):
    jewelry_type: str
    confidence: float
    detected_features: Dict[str, Any]
    view_angle: str

@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze_image(file: UploadFile = File(...)):
    try:
        contents = await file.read()

        # Save uploaded image to temp location
        import tempfile
        import os
        temp_dir = tempfile.gettempdir()
        file_path = os.path.join(temp_dir, f"upload_{datetime.now().timestamp()}.jpg")

        with open(file_path, "wb") as f:
            f.write(contents)

        result = await classifier.classify(contents)

        # Add file path to result for later use
        result["image_path"] = file_path

        return AnalyzeResponse(
            jewelry_type=result["type"],
            confidence=result["confidence"],
            detected_features=result["features"],
            view_angle=result["view_angle"]
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

class GenerateRequest(BaseModel):
    jewelry_type: str
    parameters: Dict[str, Any]
    metal_type: str = "oro_blanco_18k"
    stone_type: str = "diamond"
    stone_carats: float = 0.5
    ring_size: Optional[float] = 7.0
    setting_style: str = "prong_4_round"
    finish_type: str = "pulido_espejo"
    image_path: Optional[str] = None
    use_ai_reconstruction: bool = False

class GenerateResponse(BaseModel):
    model_id: str
    vertices: int
    faces: int
    estimated_weight: float
    dimensions: Dict[str, float]

# WebSocket endpoint for real-time progress updates
@app.websocket("/ws/{client_id}")
async def websocket_endpoint(websocket: WebSocket, client_id: str):
    await manager.connect(websocket, client_id)
    try:
        while True:
            data = await websocket.receive_text()
            # Handle incoming messages
            message = json.loads(data)
            if message.get("type") == "subscribe":
                job_id = message.get("job_id")
                if job_id:
                    manager.subscribe_to_job(client_id, job_id)
    except WebSocketDisconnect:
        manager.disconnect(client_id)

# New cloud-based generation endpoint
@app.post("/generate-cloud")
async def generate_model_cloud(
    files: List[UploadFile] = File(...),  # Now accepts multiple files
    quality: str = Form("standard"),  # Receive quality from frontend
    texture_prompt: str = Form(""),  # Receive texture_prompt from frontend
    background_tasks: BackgroundTasks = BackgroundTasks()
):
    """
    Cloud-based 3D generation endpoint with real-time progress
    Supports multiple images (up to 8) for better quality
    Similar to Meshy.ai's workflow
    """
    try:
        # Validate number of files
        if len(files) > 8:
            raise HTTPException(status_code=400, detail="Maximum 8 images allowed")
        if len(files) == 0:
            raise HTTPException(status_code=400, detail="At least one image is required")

        # Generate job ID
        job_id = str(uuid.uuid4())

        # Save all uploaded files
        temp_paths = []
        for i, file in enumerate(files):
            temp_path = f"/tmp/{job_id}_{i}_{file.filename}"
            with open(temp_path, "wb") as f:
                contents = await file.read()
                f.write(contents)
            temp_paths.append(temp_path)

        # Store job info
        active_jobs[job_id] = {
            "status": "starting",
            "image_paths": temp_paths,  # Now storing multiple paths
            "quality": quality,
            "texture_prompt": texture_prompt
        }

        # Create async callback for progress updates
        async def progress_callback(data):
            await manager.send_job_update(job_id, data)

        # Create wrapper to handle async task properly
        async def run_generation():
            try:
                # Use real Meshy API integration with quality preset
                result = await meshy_generator.generate_3d_from_image(
                    image_paths=temp_paths,  # Now passing multiple paths
                    output_dir=f"/tmp/gabimore_{job_id}",
                    quality=quality,  # Pass the quality preset from frontend
                    texture_prompt=texture_prompt.strip() if texture_prompt.strip() else None,  # Pass texture prompt
                    progress_callback=lambda pct, msg: asyncio.create_task(
                        manager.send_job_update(job_id, {
                            "status": "processing",
                            "progress": pct,
                            "message": msg
                        })
                    )
                )

                # Store result for later retrieval
                active_jobs[job_id]["result"] = result

                # Final success message
                await manager.send_job_update(job_id, {
                    "status": "completed",
                    "progress": 100,
                    "message": "Modelo 3D generado correctamente"
                })

            except ValueError as e:
                logger.error(f"Configuration error: {e}")
                await manager.send_job_update(job_id, {
                    "status": "failed",
                    "progress": 0,
                    "message": "Error: Configura MESHY_API_KEY"
                })
            except Exception as e:
                import traceback
                error_detail = traceback.format_exc()
                logger.error(f"Generation failed: {e}\n{error_detail}")
                await manager.send_job_update(job_id, {
                    "status": "failed",
                    "progress": 0,
                    "message": f"Error: {str(e)}"
                })

        # Start generation in background
        background_tasks.add_task(run_generation)

        # Return job ID immediately
        return {
            "job_id": job_id,
            "status": "started",
            "message": "Generation started, connect to WebSocket for progress updates"
        }

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

# Get job status endpoint
@app.get("/job-status/{job_id}")
async def get_job_status(job_id: str):
    """Get current status of a generation job"""
    status = cloud_generator.get_job_status(job_id)
    if not status:
        raise HTTPException(status_code=404, detail="Job not found")

    return {
        "job_id": job_id,
        "status": status["status"].value if hasattr(status["status"], "value") else status["status"],
        "progress": status["progress"],
        "message": status["message"]
    }

# Get generated model endpoint
@app.get("/get-generated-model/{job_id}")
async def get_generated_model(job_id: str):
    """Get the generated 3D model once job is complete"""
    if job_id not in active_jobs:
        raise HTTPException(status_code=404, detail="Job not found")

    job_data = active_jobs[job_id]
    result = job_data.get("result")

    if not result:
        raise HTTPException(status_code=400, detail="Generation not complete")

    # Get GLB path from Meshy result
    glb_path = result["model_files"].get("glb")
    if not glb_path or not os.path.exists(glb_path):
        raise HTTPException(status_code=404, detail="GLB model not found")

    # Calculate stats from task data
    task_data = result.get("task_data", {})
    model_urls = task_data.get("model_urls", {})

    # Return model data
    return {
        "job_id": job_id,
        "model_url": f"/api/download/{job_id}/model.glb",
        "stats": {
            "topology": {
                "faces": task_data.get("face_count", 0),
                "vertices": task_data.get("vertex_count", 0),
                "triangles": task_data.get("face_count", 0)
            },
            "task_id": result["task_id"],
            "available_formats": list(result["model_files"].keys()),
            "has_pbr_textures": len(result["texture_files"]) > 0
        },
        "download_url": f"/api/download/{job_id}/model.glb",
        "thumbnail_url": result.get("thumbnail_url", "")
    }

@app.post("/generate", response_model=GenerateResponse)
async def generate_model(request: GenerateRequest):
    try:
        # NUEVO: Si hay imagen, usar el pipeline real de imagen a 3D
        if request.image_path and request.use_ai_reconstruction:
            result = image_pipeline.process(
                image_path=request.image_path,
                jewelry_type=request.jewelry_type,
                ring_size_us=request.ring_size,
                target_faces=30000,
                smooth_iterations=3
            )

            # Guardar el modelo para exportación posterior
            model_id = str(uuid.uuid4())
            mesh = result["mesh"]

            # Guardar temporalmente para exportación
            export_path = os.path.join("exports", f"{model_id}.glb")
            os.makedirs("exports", exist_ok=True)
            mesh.export(export_path)

            # Calcular peso estimado
            metal_density = settings.METAL_TYPES[request.metal_type]["density"]
            volume_cm3 = mesh.volume / 1000 if mesh.is_watertight else 1.0
            estimated_weight = volume_cm3 * metal_density

            return GenerateResponse(
                model_id=model_id,
                vertices=len(mesh.vertices),
                faces=len(mesh.faces),
                estimated_weight=estimated_weight,
                dimensions={
                    "width": float(mesh.bounding_box.extents[0]),
                    "height": float(mesh.bounding_box.extents[1]),
                    "depth": float(mesh.bounding_box.extents[2])
                }
            )
        # Fallback al generador paramétrico si no hay imagen
        elif request.jewelry_type == "ring":
            model = await ring_builder.build(
                ring_size=request.ring_size,
                metal_type=request.metal_type,
                stone_type=request.stone_type,
                stone_carats=request.stone_carats,
                setting_style=request.setting_style,
                parameters=request.parameters,
                image_path=request.image_path,
                use_ai_reconstruction=False  # Forzar paramétrico si no hay imagen real
            )
            return GenerateResponse(
                model_id=model["id"],
                vertices=model["vertices"],
                faces=model["faces"],
                estimated_weight=model["weight"],
                dimensions=model["dimensions"]
            )
        else:
            raise HTTPException(status_code=501, detail=f"Tipo {request.jewelry_type} aún no implementado")

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

class ExportRequest(BaseModel):
    model_id: str
    format: str
    include_stones: bool = True
    separate_components: bool = False

@app.post("/export")
async def export_model(request: ExportRequest):
    try:
        file_path = await exporter.export(
            model_id=request.model_id,
            format=request.format.lower(),
            include_stones=request.include_stones,
            separate_components=request.separate_components
        )

        return FileResponse(
            file_path,
            media_type="application/octet-stream",
            filename=os.path.basename(file_path)
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

class TechSheetRequest(BaseModel):
    model_id: str
    project_name: str
    reference: str
    designer_name: str = "GabiMore"
    include_renders: bool = True

@app.post("/techsheet")
async def generate_techsheet(request: TechSheetRequest):
    try:
        pdf_path = await techsheet_generator.generate(
            model_id=request.model_id,
            project_name=request.project_name,
            reference=request.reference,
            designer_name=request.designer_name,
            include_renders=request.include_renders
        )

        return FileResponse(
            pdf_path,
            media_type="application/pdf",
            filename=f"{request.reference}_ficha_tecnica.pdf"
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/model/{model_id}")
async def get_model(model_id: str):
    """Serve GLB model file for frontend visualization"""
    file_path = os.path.join("exports", f"{model_id}.glb")
    if os.path.exists(file_path):
        return FileResponse(
            file_path,
            media_type="model/gltf-binary",
            filename=f"{model_id}.glb"
        )
    else:
        raise HTTPException(status_code=404, detail="Model not found")

@app.api_route("/api/download/{job_id}/{filename}", methods=["GET", "HEAD"])
async def download_file(job_id: str, filename: str, request: Request):
    """Serve files downloaded from Meshy API or download if not cached locally"""
    import httpx

    file_path = f"/tmp/gabimore_{job_id}/{filename}"

    # Si el archivo ya existe localmente, servirlo
    if os.path.exists(file_path):
        # Determine media type
        if filename.endswith(".glb"):
            media_type = "model/gltf-binary"
        elif filename.endswith(".fbx"):
            media_type = "application/octet-stream"
        elif filename.endswith(".obj"):
            media_type = "application/octet-stream"
        else:
            media_type = "application/octet-stream"

        # For HEAD requests, return headers without body
        if request.method == "HEAD":
            from fastapi import Response
            response = Response(
                content="",
                media_type=media_type,
                headers={
                    "Content-Disposition": f"attachment; filename={filename}",
                    "Content-Length": str(os.path.getsize(file_path))
                }
            )
            return response

        return FileResponse(
            file_path,
            media_type=media_type,
            filename=filename
        )

    # Si no existe, intentar descargarlo desde Meshy
    meshy_api_key = os.getenv("MESHY_API_KEY", "msy_CF5sFs1HKjhvsb9z5IfddHbPNWrpD4gmQNVQ")
    if not meshy_api_key:
        raise HTTPException(status_code=404, detail="File not found and no Meshy API key configured")

    try:
        async with httpx.AsyncClient() as client:
            # Primero obtener los detalles del task desde Meshy
            headers = {"Authorization": f"Bearer {meshy_api_key}"}
            response = await client.get(
                f"https://api.meshy.ai/openapi/v1/image-to-3d/{job_id}",
                headers=headers
            )

            if response.status_code != 200:
                raise HTTPException(status_code=404, detail="Model not found in Meshy API")

            task_data = response.json()
            model_urls = task_data.get("model_urls", {})

            # Obtener la URL del formato solicitado
            format_key = filename.replace("model.", "").split(".")[0]
            download_url = model_urls.get(format_key)

            if not download_url:
                raise HTTPException(status_code=404, detail=f"Format {format_key} not available for this model")

            # Descargar el archivo desde la URL de Meshy
            download_response = await client.get(download_url)

            if download_response.status_code != 200:
                raise HTTPException(status_code=500, detail="Failed to download model from Meshy")

            # Crear directorio si no existe
            os.makedirs(f"/tmp/gabimore_{job_id}", exist_ok=True)

            # Guardar el archivo localmente para cache
            with open(file_path, "wb") as f:
                f.write(download_response.content)

            # Determine media type
            if filename.endswith(".glb"):
                media_type = "model/gltf-binary"
            elif filename.endswith(".fbx"):
                media_type = "application/octet-stream"
            elif filename.endswith(".obj"):
                media_type = "application/octet-stream"
            else:
                media_type = "application/octet-stream"

            # For HEAD requests, return headers without body
            if request.method == "HEAD":
                from fastapi import Response
                response = Response(
                    content="",
                    media_type=media_type,
                    headers={
                        "Content-Disposition": f"attachment; filename={filename}",
                        "Content-Length": str(os.path.getsize(file_path))
                    }
                )
                return response

            return FileResponse(
                file_path,
                media_type=media_type,
                filename=filename
            )

    except Exception as e:
        logger.error(f"Error downloading model from Meshy: {e}")
        raise HTTPException(status_code=500, detail=f"Error downloading model: {str(e)}")

@app.post("/api/refine-image")
async def refine_image_endpoint(request: dict):
    """
    Aplica modificaciones a una imagen usando Meshy Image-to-Image.

    Args:
        {
            "image_url": "URL de la imagen original",
            "refinement_prompt": "Prompt optimizado para los cambios"
        }

    Returns:
        {"refined_image_url": "URL de la imagen modificada"}
    """
    try:
        image_url = request.get("image_url", "").strip()
        refinement_prompt = request.get("refinement_prompt", "").strip()

        if not image_url or not refinement_prompt:
            raise HTTPException(
                status_code=400,
                detail="Faltan image_url y/o refinement_prompt"
            )

        # Configurar headers para Meshy API
        meshy_key = os.getenv("MESHY_API_KEY")
        if not meshy_key:
            raise HTTPException(status_code=500, detail="MESHY_API_KEY no configurada")

        headers = {
            "Authorization": f"Bearer {meshy_key}",
            "Content-Type": "application/json"
        }

        # Payload para Meshy Image-to-Image
        payload = {
            "reference_image_urls": [image_url],
            "prompt": refinement_prompt,
            "ai_model": "nano-banana-pro",
            "art_style": "realistic",
            "negative_prompt": "distorted, blurry, low quality, watermark, text, signature"
        }

        # Crear tarea en Meshy
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                "https://api.meshy.ai/openapi/v1/image-to-image",
                headers=headers,
                json=payload
            )

        if response.status_code not in [200, 202]:
            raise HTTPException(
                status_code=500,
                detail=f"Error en Meshy Image-to-Image: {response.text}"
            )

        task_data = response.json()
        task_id = task_data["result"]

        # Polling hasta completar
        poll_url = f"https://api.meshy.ai/openapi/v1/image-to-image/{task_id}"
        max_wait = 120.0
        poll_interval = 5.0
        start_time = time.time()

        async with httpx.AsyncClient(timeout=30.0) as client:
            while True:
                if time.time() - start_time > max_wait:
                    raise HTTPException(
                        status_code=408,
                        detail="Timeout esperando refinamiento de imagen"
                    )

                poll_response = await client.get(poll_url, headers=headers)
                poll_response.raise_for_status()
                task = poll_response.json()

                status = task.get("status", "UNKNOWN")
                logger.info(f"Refine image polling: {status}")

                if status == "SUCCEEDED":
                    refined_url = task.get("result", "")
                    if not refined_url:
                        raise HTTPException(
                            status_code=500,
                            detail="Meshy no devolvió URL de imagen refinada"
                        )

                    return {"refined_image_url": refined_url}

                elif status in ["FAILED", "EXPIRED"]:
                    error_msg = task.get("task_error", {})
                    raise HTTPException(
                        status_code=500,
                        detail=f"Refinamiento falló: {error_msg}"
                    )

                await asyncio.sleep(poll_interval)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error en refine-image: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/list-models")
async def list_generated_models():
    """Lista todos los modelos 3D generados desde todas las fuentes (Meshy, Tripo, locales)"""
    import httpx
    from datetime import datetime
    import os
    import glob

    models = []

    # 1. PRIMERO: Buscar modelos locales generados (Tripo y otros)
    logger.info("[list-models] Buscando modelos locales en /tmp/gabimore_*")
    try:
        local_dirs = glob.glob("/tmp/gabimore_*")
        for dir_path in local_dirs:
            job_id = os.path.basename(dir_path).replace("gabimore_", "")
            glb_path = os.path.join(dir_path, "model.glb")

            if os.path.exists(glb_path):
                # Obtener información del archivo
                stat_info = os.stat(glb_path)
                created_at = int(stat_info.st_mtime)
                file_size = stat_info.st_size

                # Buscar thumbnail si existe
                thumbnail_files = glob.glob(f"{dir_path}/*thumbnail*") + glob.glob(f"{dir_path}/*preview*")
                thumbnail_url = ""
                if thumbnail_files:
                    thumbnail_file = os.path.basename(thumbnail_files[0])
                    thumbnail_url = f"/api/download/{job_id}/{thumbnail_file}"

                models.append({
                    "id": job_id,
                    "created_at": created_at,
                    "file_size": file_size,
                    "formats": ["glb"],
                    "has_textures": True,  # Asumir que tiene texturas
                    "glb_url": f"/api/download/{job_id}/model.glb",
                    "thumbnail_url": thumbnail_url,
                    "status": "SUCCEEDED",
                    "progress": 100,
                    "source": "local"  # Indicar que es local
                })

        logger.info(f"[list-models] Encontrados {len([m for m in models if m.get('source') == 'local'])} modelos locales")

    except Exception as e:
        logger.error(f"[list-models] Error buscando modelos locales: {e}")

    # 2. SEGUNDO: Obtener modelos de Meshy API
    meshy_api_key = os.getenv("MESHY_API_KEY", "msy_CF5sFs1HKjhvsb9z5IfddHbPNWrpD4gmQNVQ")

    logger.info(f"[list-models] MESHY_API_KEY configured: {bool(meshy_api_key)}")

    if not meshy_api_key:
        logger.warning("[list-models] No MESHY_API_KEY found, solo retornando modelos locales")

    # 3. TERCERO: Obtener modelos de Meshy API (si hay API key)
    if meshy_api_key:
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                headers = {
                    "Authorization": f"Bearer {meshy_api_key}"
                }

                # Obtener la lista de tareas de AMBOS endpoints: image-to-3d y multi-image-to-3d
                logger.info("[list-models] Fetching from Meshy API...")
                all_tasks = []

                # 1. Consultar image-to-3d
                logger.info("[list-models] Fetching image-to-3d tasks...")
                response1 = await client.get(
                    "https://api.meshy.ai/openapi/v1/image-to-3d",
                    headers=headers,
                    params={
                        "page_size": 50,
                        "order_by": "-created_at"
                    }
                )

                if response1.status_code == 200:
                    data1 = response1.json()
                    if isinstance(data1, dict):
                        tasks1 = data1.get("data", data1.get("result", []))
                    elif isinstance(data1, list):
                        tasks1 = data1
                    else:
                        tasks1 = []
                    logger.info(f"[list-models] Found {len(tasks1)} image-to-3d tasks")
                    all_tasks.extend(tasks1)

                # 2. Consultar multi-image-to-3d
                logger.info("[list-models] Fetching multi-image-to-3d tasks...")
                response2 = await client.get(
                    "https://api.meshy.ai/openapi/v1/multi-image-to-3d",
                    headers=headers,
                    params={
                        "page_size": 50,
                        "order_by": "-created_at"
                    }
                )

                if response2.status_code == 200:
                    data2 = response2.json()
                    if isinstance(data2, dict):
                        tasks2 = data2.get("data", data2.get("result", []))
                    elif isinstance(data2, list):
                        tasks2 = data2
                    else:
                        tasks2 = []
                    logger.info(f"[list-models] Found {len(tasks2)} multi-image-to-3d tasks")
                    all_tasks.extend(tasks2)

                # Ordenar todas las tareas por fecha de creación (más reciente primero)
                all_tasks.sort(key=lambda x: x.get('created_at', 0), reverse=True)
                tasks = all_tasks
                logger.info(f"[list-models] Combined total: {len(tasks)} tasks from both endpoints")

                if tasks:
                    for task in tasks:
                        task_status = task.get("status", "").upper()
                        logger.debug(f"[list-models] Task {task.get('id')[:8]}... has status: {task_status}")

                        # Solo incluir tareas completadas exitosamente (SUCCEEDED en mayúsculas)
                        if task_status == "SUCCEEDED":
                            # Verificar si ya tenemos este modelo localmente (evitar duplicados)
                            task_id = task["id"]
                            if any(m["id"] == task_id for m in models):
                                logger.debug(f"[list-models] Skipping duplicate model {task_id}")
                                continue

                            # Obtener URLs de los modelos
                            model_urls = task.get("model_urls", {})
                            texture_urls = task.get("texture_urls", {})

                            # Determinar formatos disponibles
                            formats = []
                            if model_urls.get("glb"):
                                formats.append("glb")
                            if model_urls.get("fbx"):
                                formats.append("fbx")
                            if model_urls.get("obj"):
                                formats.append("obj")
                            if model_urls.get("usdz"):
                                formats.append("usdz")

                            # Estimar el tamaño del archivo (si no está disponible, usar un valor aproximado)
                            file_size = 5 * 1024 * 1024  # 5MB aproximado

                            # Verificar si el modelo ya está descargado localmente
                            local_path = f"/tmp/gabimore_{task['id']}/model.glb"
                            if os.path.exists(local_path):
                                file_size = os.path.getsize(local_path)
                                # Usar la URL local si ya está descargado
                                glb_url = f"/api/download/{task['id']}/model.glb"
                            else:
                                # Usar nuestra API que descargará de Meshy si es necesario
                                glb_url = f"/api/download/{task['id']}/model.glb"

                            models.append({
                                "id": task["id"],
                                "created_at": task.get("created_at", ""),
                                "file_size": file_size,
                                "formats": formats,
                                "has_textures": bool(texture_urls),
                                "glb_url": glb_url,
                                "thumbnail_url": task.get("thumbnail_url", ""),
                                "status": task_status,
                                "progress": task.get("progress", 100),
                                "source": "meshy"  # Indicar que es de Meshy
                            })

                    logger.info(f"[list-models] Added {len([m for m in models if m.get('source') == 'meshy'])} models from Meshy API")

        except Exception as e:
            logger.error(f"[list-models] Exception fetching from Meshy API: {e}")
            import traceback
            logger.error(traceback.format_exc())

    # 4. CUARTO: Generar nombres descriptivos usando Claude Vision para modelos con thumbnail
    logger.info("[list-models] Generando nombres descriptivos para modelos...")

    import asyncio
    async def generate_names_for_models():
        """Generar nombres descriptivos para modelos con thumbnails"""
        for model in models:
            if model.get("thumbnail_url") and not model.get("name"):
                try:
                    # Usar la función generate_model_name que ya existe
                    from anthropic import Anthropic
                    import base64

                    api_key = os.getenv("ANTHROPIC_API_KEY")
                    if not api_key:
                        continue

                    client = Anthropic(api_key=api_key)
                    thumbnail_url = model["thumbnail_url"]

                    # Descargar thumbnail si es necesario
                    image_data = None
                    if thumbnail_url.startswith("http"):
                        import httpx
                        async with httpx.AsyncClient(timeout=10.0) as http_client:
                            img_response = await http_client.get(thumbnail_url)
                            if img_response.status_code == 200:
                                image_data = img_response.content
                    elif "/api/download/" in thumbnail_url:
                        # Es una imagen local, leerla directamente
                        parts = thumbnail_url.split("/api/download/")
                        if len(parts) == 2:
                            path_parts = parts[1].split("/")
                            if len(path_parts) == 2:
                                file_path = f"/tmp/gabimore_{path_parts[0]}/{path_parts[1]}"
                                if os.path.exists(file_path):
                                    with open(file_path, "rb") as f:
                                        image_data = f.read()

                    if image_data:
                        b64 = base64.b64encode(image_data).decode("utf-8")

                        # Generar nombre con Claude
                        message = client.messages.create(
                            model="claude-sonnet-4-5-20250929",
                            max_tokens=50,
                            system="Eres un experto en joyería. Analiza la imagen y genera un título descriptivo corto (máximo 6 palabras) en español para esta pieza de joyería. Solo responde con el título, sin explicaciones. Ejemplos: 'Solitario Oro Blanco Diamante', 'Pendientes Rubí Oro Rosa', 'Pulsera Tennis Diamantes', 'Anillo Serpiente Esmeralda Oro'.",
                            messages=[{
                                "role": "user",
                                "content": [
                                    {
                                        "type": "image",
                                        "source": {
                                            "type": "base64",
                                            "media_type": "image/png",
                                            "data": b64,
                                        },
                                    },
                                    {"type": "text", "text": "Nombra esta joya."}
                                ],
                            }],
                        )

                        name = message.content[0].text.strip().strip('"\'.,').strip()
                        if len(name) > 50:
                            name = name[:50]
                        model["name"] = name

                except Exception as e:
                    logger.debug(f"[list-models] No se pudo generar nombre para {model['id']}: {e}")
                    continue

    # Ejecutar la generación de nombres
    try:
        await generate_names_for_models()
    except Exception as e:
        logger.error(f"[list-models] Error generando nombres: {e}")

    # 5. QUINTO: Asignar nombres por defecto para modelos sin nombre
    for i, model in enumerate(models):
        if not model.get("name"):
            # Usar el sistema de nombres original pero mejorado
            jewelry_types = [
                "Pendiente Ala Plata Detallada",
                "Alianza Oro Rosa Estrellas Diamante",
                "Anillo Solitario Zafiro Oro Negro",
                "Anillo Sello Langosta Oro Rosa",
                "Anillo Ocean Lover Langosta Oro",
                "Anillo Langosta Oro Dos Tonos",
                "Anillo Serpiente Esmeralda Oro",
                "Anillo Moneda Romana Oro Emerald",
                "Anillo Rubí Halo Oro Blanco",
                "Anillo Solitario Rubí Oro Blanco",
                "Anillo Escultura Perla Negra Corona",
                "Anillo Solitario Oro Rosa Cuarzo",
                "Anillo Eternidad Zafiro Oro Rosa",
                "Anillo Flor Piedra Negra Oro"
            ]

            # Usar el índice para asignar nombres únicos de manera consistente
            name_index = (hash(model["id"]) % len(jewelry_types))
            model["name"] = jewelry_types[name_index]

    # 6. SEXTO: Ordenar todos los modelos por fecha de creación (más reciente primero)
    def get_sort_key(model):
        created_at = model.get("created_at", 0)
        # Convertir a timestamp si es string de fecha ISO
        if isinstance(created_at, str):
            try:
                from datetime import datetime
                dt = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
                return dt.timestamp()
            except:
                return 0
        return created_at if isinstance(created_at, (int, float)) else 0

    models.sort(key=get_sort_key, reverse=True)

    total_models = len(models)
    limited_models = models[:30]  # Limitar a 30 modelos más recientes

    logger.info(f"[list-models] Retornando {len(limited_models)} modelos de {total_models} totales")
    logger.info(f"[list-models] Fuentes: {len([m for m in limited_models if m.get('source') == 'local'])} locales, {len([m for m in limited_models if m.get('source') == 'meshy'])} Meshy")

    return {"models": limited_models, "total": total_models}


@app.get("/api/quality-presets")
async def get_quality_presets():
    """Devuelve los presets de calidad disponibles para el frontend."""
    from quality_presets import QUALITY_PRESETS

    return {
        key: {
            "name": preset["name"],
            "description": preset["description"],
            "estimated_time": preset["estimated_time"],
            "credits_cost": preset["credits_cost"],
            "polycount": preset["target_polycount"],
            "topology": preset["topology"],
        }
        for key, preset in QUALITY_PRESETS.items()
    }

@app.post("/api/enhance-prompt")
async def enhance_prompt(request: dict):
    """
    ENDPOINT 1: Mejora el prompt del usuario con Claude.
    El usuario verá el resultado y podrá editarlo antes de generar.

    Request: {"description": "anillo oro blanco con diamante"}
    Response: {"enhanced_prompt": "3D product render of a single..."}
    """
    description = request.get("description", "")
    if not description.strip():
        return JSONResponse(status_code=400, content={"error": "Descripción vacía"})

    try:
        enhancer = get_prompt_enhancer()
        enhanced = await enhancer.enhance(description)
        return {"enhanced_prompt": enhanced, "original": description}
    except Exception as e:
        logger.error(f"Error en enhance-prompt: {e}")
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.post("/api/describe-image")
async def describe_image(file: UploadFile = File(...)):
    """
    ENDPOINT: Analiza imagen de joya con Claude Vision y genera descripción técnica.

    Recibe una imagen y usa Claude Vision para describirla como prompt de joyería
    optimizado para Nano Banana / Image-to-Image.

    Request: Multipart form con archivo de imagen
    Response: {"image_url": "http://localhost:8000/api/download/{job_id}/original.ext",
              "description": "Ring in bright yellow gold...",
              "job_id": "abc123"}
    """
    import base64
    import uuid
    import os
    from anthropic import Anthropic

    try:
        # Leer imagen y convertir a base64
        image_bytes = await file.read()
        if len(image_bytes) > 10 * 1024 * 1024:  # 10MB limit
            raise HTTPException(status_code=400, detail="Imagen demasiado grande (máximo 10MB)")

        b64 = base64.b64encode(image_bytes).decode("utf-8")

        # Detectar tipo de imagen
        suffix = file.filename.lower().split('.')[-1] if file.filename else 'jpeg'
        mime_map = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png"}
        media_type = mime_map.get(suffix, "image/jpeg")

        # Guardar imagen temporalmente para obtener URL local
        job_id = str(uuid.uuid4())[:8]
        temp_dir = f"/tmp/gabimore_{job_id}"
        os.makedirs(temp_dir, exist_ok=True)
        image_path = f"{temp_dir}/original.{suffix}"
        with open(image_path, "wb") as f:
            f.write(image_bytes)

        # Claude Vision describe la joya
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise HTTPException(status_code=500, detail="ANTHROPIC_API_KEY no configurada")

        client = Anthropic(api_key=api_key)

        message = client.messages.create(
            model="claude-sonnet-4-5-20250929",
            max_tokens=600,
            system=DESCRIBE_IMAGE_SYSTEM_PROMPT,
            messages=[{
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": media_type,
                            "data": b64,
                        },
                    },
                    {
                        "type": "text",
                        "text": "Describe esta joya en detalle para generar vistas adicionales con IA."
                    }
                ],
            }],
        )

        description = message.content[0].text.strip()
        if len(description) > 550:
            description = description[:547] + "..."

        logger.info(f"Imagen analizada: {file.filename} -> {len(description)} chars")

        # Devolver URL local de la imagen + descripción
        return {
            "image_url": f"http://localhost:8000/api/download/{job_id}/original.{suffix}",
            "description": description,
            "job_id": job_id,
        }

    except Exception as e:
        logger.error(f"Error en describe-image: {e}")
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.post("/api/generate-from-text")
async def generate_from_text(
    prompt: str = Form(...),          # Prompt (ya mejorado y revisado por el usuario)
    quality: str = Form("best"),
    texture_prompt: str = Form(""),
):
    """
    ENDPOINT 2: Pipeline completo texto → imagen → 3D.
    Recibe el prompt ya mejorado (del paso anterior) y genera el modelo 3D.

    1. Meshy Text-to-Image (Nano Banana Pro, multi-view) → genera imagen
    2. Meshy Multi-Image-to-3D → genera modelo 3D
    3. Descarga GLB y devuelve URL
    """
    import uuid
    job_id = str(uuid.uuid4())[:8]
    output_dir = f"/tmp/gabimore_{job_id}"

    try:
        pipeline = get_text_to_3d_pipeline()
        result = await pipeline.run(
            enhanced_prompt=prompt,
            output_dir=output_dir,
            quality=quality,
            texture_prompt=texture_prompt.strip() if texture_prompt else "",
        )

        glb_path = result["model_files"].get("glb")
        if not glb_path:
            return JSONResponse(status_code=500, content={"error": "No se generó GLB"})

        return {
            "model_url": f"/api/download/{job_id}/model.glb",
            "image_urls": result["image_urls"],
            "thumbnail_url": result["thumbnail_url"],
            "available_formats": list(result["model_files"].keys()),
            "enhanced_prompt": result["enhanced_prompt"],
            "job_id": job_id,
        }

    except Exception as e:
        logger.error(f"Error en generate-from-text: {e}")
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.post("/api/generate-image")
async def generate_image(request: dict):
    """
    ENDPOINT: Genera imagen(es) con Meshy Text-to-Image.

    Request: {"prompt": "...", "generate_multi_view": false}
    Response: {"image_urls": ["https://..."]}

    Coste: 9 créditos
    """
    prompt = request.get("prompt", "")
    generate_multi_view = request.get("generate_multi_view", False)

    if not prompt.strip():
        return JSONResponse(status_code=400, content={"error": "Prompt vacío"})

    try:
        pipeline = get_text_to_3d_pipeline()
        result = await pipeline.generate_image(
            prompt=prompt,
            ai_model="nano-banana-pro",
            generate_multi_view=generate_multi_view
        )

        return {"image_urls": result["image_urls"]}

    except Exception as e:
        logger.error(f"Error en generate-image: {e}")
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.post("/api/generate-3d-from-urls")
async def generate_3d_from_urls(request: dict):
    """
    ENDPOINT: Genera modelo 3D desde URLs de imágenes.

    Request: {"image_urls": ["url1", "url2", ...], "quality": "best"}
    Response: {"model_url": "/api/download/{job_id}/model.glb", ...}

    Si 1 imagen → usa /image-to-3d
    Si 2-4 imágenes → usa /multi-image-to-3d (mejor calidad)

    Coste: 30 créditos
    """
    image_urls = request.get("image_urls", [])
    quality = request.get("quality", "best")

    if not image_urls or len(image_urls) == 0:
        return JSONResponse(status_code=400, content={"error": "No se proporcionaron URLs de imágenes"})

    # Convertir URLs localhost a base64 Data URI
    processed_urls = []
    for url in image_urls:
        if "localhost" in url or "127.0.0.1" in url:
            # Es una URL local — descargar y convertir a base64
            try:
                logger.info(f"Convirtiendo localhost URL a base64: {url}")
                # Extraer path del archivo desde la URL
                # URL formato: http://localhost:8000/api/download/{job_id}/{filename}
                parts = url.split("/api/download/")
                if len(parts) == 2:
                    path_parts = parts[1].split("/")
                    if len(path_parts) == 2:
                        job_id_part = path_parts[0]
                        filename = path_parts[1]
                        file_path = f"/tmp/gabimore_{job_id_part}/{filename}"

                        if os.path.exists(file_path):
                            with open(file_path, "rb") as f:
                                image_data = f.read()

                            # Detectar mime type
                            ext = filename.lower().split('.')[-1]
                            mime_map = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png"}
                            mime = mime_map.get(ext, "image/jpeg")

                            b64 = base64.b64encode(image_data).decode("utf-8")
                            data_uri = f"data:{mime};base64,{b64}"
                            processed_urls.append(data_uri)
                            logger.info(f"URL localhost convertida a base64: {len(b64)} chars")
                            continue
                        else:
                            logger.error(f"Archivo no encontrado: {file_path}")
            except Exception as e:
                logger.error(f"Error convirtiendo localhost URL a base64: {e}")
            # Si falla la conversión, intentar pasar la URL tal cual (probablemente fallará)
            processed_urls.append(url)
        else:
            # Es una URL pública (Meshy, etc.) — pasar tal cual
            processed_urls.append(url)

    import uuid
    job_id = str(uuid.uuid4())[:8]
    output_dir = f"/tmp/gabimore_{job_id}"

    try:
        pipeline = get_text_to_3d_pipeline()

        # Generar modelo 3D desde las imágenes (usando URLs procesadas)
        model_result = await pipeline.generate_3d_from_images(
            image_urls=processed_urls,
            quality=quality,
            texture_prompt=""
        )

        # Descargar archivos
        downloaded = await pipeline.download_models(
            model_urls=model_result["model_urls"],
            output_dir=output_dir
        )

        glb_path = downloaded.get("glb")
        if not glb_path:
            return JSONResponse(status_code=500, content={"error": "No se generó GLB"})

        return {
            "model_url": f"/api/download/{job_id}/model.glb",
            "thumbnail_url": model_result.get("thumbnail_url", ""),
            "available_formats": list(downloaded.keys()),
            "task_id": model_result["task_id"],
            "job_id": job_id,
        }

    except Exception as e:
        logger.error(f"Error en generate-3d-from-urls: {e}")
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.post("/api/generate-3d-tripo")
async def generate_3d_tripo(request: dict):
    """
    Genera modelo 3D usando Tripo API en vez de Meshy.

    Request: {"image_urls": ["url1", ...]}
    Response: {"model_url": "https://...", "task_id": "...", "job_id": "..."}
    """
    image_urls = request.get("image_urls", [])

    if not image_urls:
        return JSONResponse(status_code=400, content={"error": "image_urls requeridas"})

    try:
        generator = get_tripo_generator()

        logger.info(f"Iniciando generación 3D Tripo con {len(image_urls)} imágenes")

        # Usar el nuevo método optimizado que selecciona la mejor imagen
        result = await generator.generate_3d(image_urls)

        if not result.get("model_url"):
            return JSONResponse(status_code=500, content={"error": "Tripo no generó modelo"})

        # Descargar el GLB desde Tripo para servirlo localmente
        import uuid
        job_id = str(uuid.uuid4())[:8]
        output_dir = f"/tmp/gabimore_{job_id}"
        os.makedirs(output_dir, exist_ok=True)

        logger.info(f"Descargando modelo desde: {result['model_url']}")

        async with httpx.AsyncClient(timeout=120.0) as client:
            # Descargar y guardar el modelo GLB
            model_resp = await client.get(result["model_url"])
            if model_resp.status_code == 200:
                glb_path = f"{output_dir}/model.glb"
                with open(glb_path, "wb") as f:
                    f.write(model_resp.content)
                logger.info(f"Modelo descargado exitosamente: {glb_path}")
            else:
                logger.error(f"Error descargando modelo: {model_resp.status_code}")

            # Guardar la primera imagen original para permitir identificación posterior
            if image_urls:
                try:
                    first_image_url = image_urls[0]
                    logger.info(f"Guardando imagen original desde: {first_image_url}")

                    if first_image_url.startswith("data:"):
                        # Handle data URLs
                        import base64
                        header, b64_data = first_image_url.split(",", 1)
                        image_data = base64.b64decode(b64_data)
                    else:
                        # Handle regular URLs
                        image_resp = await client.get(first_image_url)
                        if image_resp.status_code == 200:
                            image_data = image_resp.content
                        else:
                            logger.warning(f"No se pudo descargar imagen original: {image_resp.status_code}")
                            image_data = None

                    if image_data:
                        # Convert to JPEG and save
                        from PIL import Image
                        import io
                        img = Image.open(io.BytesIO(image_data))

                        # Convert to RGB if needed
                        if img.mode in ('RGBA', 'LA', 'P'):
                            background = Image.new('RGB', img.size, (255, 255, 255))
                            if img.mode == 'P':
                                img = img.convert('RGBA')
                            background.paste(img, mask=img.split()[-1] if img.mode == 'RGBA' else None)
                            img = background
                        elif img.mode != 'RGB':
                            img = img.convert('RGB')

                        original_path = f"{output_dir}/original.jpeg"
                        img.save(original_path, format='JPEG', quality=95)
                        logger.info(f"Imagen original guardada: {original_path}")

                except Exception as e:
                    logger.warning(f"Error guardando imagen original: {e}")
                    # Continue without failing - the model is still valid

        return {
            "model_url": f"/api/download/{job_id}/model.glb",
            "tripo_model_url": result["model_url"],
            "rendered_image_url": result.get("rendered_image_url", ""),
            "task_id": result["task_id"],
            "job_id": job_id,
        }

    except ValueError as ve:
        logger.error(f"Error de configuración en generate-3d-tripo: {ve}")
        return JSONResponse(status_code=400, content={"error": f"Configuración: {str(ve)}"})
    except Exception as e:
        import traceback
        logger.error(f"Error en generate-3d-tripo: {e}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.post("/api/generate-model-name")
async def generate_model_name(request: dict):
    """
    Claude Vision analiza la thumbnail o imagen del modelo y genera
    un título descriptivo corto.

    Request: {"image_url": "https://assets.meshy.ai/.../thumbnail.png"}
    Response: {"name": "Anillo Solitario Oro Blanco con Diamante Brillante"}
    """
    image_url = request.get("image_url", "")

    if not image_url:
        return JSONResponse(status_code=400, content={"error": "image_url requerida"})

    try:
        from anthropic import Anthropic
        import httpx, base64

        client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

        # Descargar la imagen para enviarla a Claude
        async with httpx.AsyncClient(timeout=30.0) as http_client:
            img_response = await http_client.get(image_url)
            if img_response.status_code != 200:
                return {"name": "Joya sin nombre"}

            b64 = base64.b64encode(img_response.content).decode("utf-8")

        # Claude genera un nombre descriptivo
        message = client.messages.create(
            model="claude-sonnet-4-5-20250929",
            max_tokens=50,
            system="Eres un experto en joyería. Analiza la imagen y genera un título descriptivo corto (máximo 6 palabras) en español para esta pieza de joyería. Solo responde con el título, sin explicaciones. Ejemplos: 'Solitario Oro Blanco Diamante', 'Pendientes Rubí Oro Rosa', 'Pulsera Tennis Diamantes', 'Anillo Serpiente Esmeralda Oro'.",
            messages=[{
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": b64,
                        },
                    },
                    {"type": "text", "text": "Nombra esta joya."}
                ],
            }],
        )

        name = message.content[0].text.strip()
        # Limpiar: quitar comillas, puntos, limitar largo
        name = name.strip('"\'.,').strip()
        if len(name) > 50:
            name = name[:50]

        return {"name": name}

    except Exception as e:
        logger.error(f"Error generando nombre: {e}")
        return {"name": "Joya sin nombre"}

async def _convert_localhost_to_base64(url: str) -> str:
    """Convierte URL localhost a base64 data URI."""
    if "localhost" not in url and "127.0.0.1" not in url:
        return url

    try:
        logger.info(f"Convirtiendo localhost URL a base64: {url}")
        # URL formato: http://localhost:8000/api/download/{job_id}/{filename}
        parts = url.split("/api/download/")
        if len(parts) == 2:
            path_parts = parts[1].split("/")
            if len(path_parts) == 2:
                job_id_part = path_parts[0]
                filename = path_parts[1]
                file_path = f"/tmp/gabimore_{job_id_part}/{filename}"

                if os.path.exists(file_path):
                    with open(file_path, "rb") as f:
                        image_data = f.read()

                    # Detectar tipo MIME
                    ext = filename.lower().split('.')[-1]
                    mime_map = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png", "gif": "image/gif"}
                    mime = mime_map.get(ext, "image/jpeg")

                    import base64
                    b64 = base64.b64encode(image_data).decode("utf-8")
                    data_uri = f"data:{mime};base64,{b64}"
                    logger.info(f"URL localhost convertida a base64: {len(b64)} chars")
                    return data_uri
                else:
                    logger.error(f"Archivo no encontrado: {file_path}")
    except Exception as e:
        logger.error(f"Error convirtiendo localhost URL a base64: {e}")

    # Fallback: devolver URL original
    return url


@app.post("/api/generate-validated-views")
async def generate_validated_views(request: dict):
    """
    Genera 3 vistas validadas por Claude Vision.
    Para cada vista (TOP, FRONT, RIGHT):
    1. Genera imagen con Meshy
    2. Claude Vision verifica si el ángulo es correcto
    3. Si no, regenera con prompt ajustado (máx 3 intentos)
    """
    image_url = request.get("image_url", "")
    prompt = request.get("prompt", "")

    if not image_url:
        return JSONResponse(status_code=400, content={"error": "image_url requerida"})

    # Primero: Pedimos a Claude que DESCRIBA la joya de la imagen original
    # Esto es crucial para generar vistas coherentes
    if not prompt:
        prompt = "jewelry piece"

    from anthropic import Anthropic
    anthropic_client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

    headers = {
        "Authorization": f"Bearer {os.getenv('MESHY_API_KEY')}",
        "Content-Type": "application/json",
    }

    # Convertir localhost a base64 si es necesario
    original_image_url = image_url
    if "localhost" in image_url or "127.0.0.1" in image_url:
        original_image_url = await _convert_localhost_to_base64(image_url)

    # Definir las 3 vistas con criterios de validación
    views = [
        {
            "name": "TOP",
            "prompt_suffix": "Viewed from DIRECTLY ABOVE, looking STRAIGHT DOWN at the ring lying flat on a surface. The camera is positioned vertically above the ring pointing downward. The ring band forms a COMPLETE CIRCLE or OVAL shape visible from above, like looking down at a donut. The decorative top/medallion is visible in the center-top of the circular band. Clean white background, studio lighting, sharp focus, 8K",
            "validation": "Is this image showing a ring from DIRECTLY ABOVE, looking STRAIGHT DOWN? Key check: can I see the ring band forming a complete CIRCULAR or OVAL shape, like looking down at a donut lying flat? The ring hole/opening should be clearly visible. If I mainly see the front face of a medallion/setting without seeing the circular band shape, this is NOT a top view. Answer only YES or NO."
        },
        {
            "name": "FRONT",
            "prompt_suffix": "Viewed from DIRECTLY IN FRONT at eye level, looking STRAIGHT at the decorative face/medallion/setting of the ring. The camera is level and centered on the front face. The ring band extends to the LEFT and RIGHT sides symmetrically. The decorative element (medallion, stone, setting) faces the camera directly. Clean white background, studio lighting, sharp focus, 8K",
            "validation": "Is this image showing a ring from DIRECTLY IN FRONT at eye level, with the decorative face/medallion/setting facing the camera? Key check: the ring band should extend to both LEFT and RIGHT sides symmetrically, and the decorative front face should be clearly visible facing forward. If the view is from above or from the side, this is NOT a front view. Answer only YES or NO."
        },
        {
            "name": "RIGHT",
            "prompt_suffix": "Viewed from the RIGHT SIDE at eye level, showing the thin PROFILE SILHOUETTE of the ring. The camera is positioned at 90 degrees to the right. Shows the THICKNESS of the band and the HEIGHT of any setting/medallion rising above it. The front decorative face is NOT visible — only the thin side edge. Like looking at a coin from the side. Clean white background, studio lighting, sharp focus, 8K",
            "validation": "Is this image showing a ring from the SIDE, showing its thin PROFILE? Key check: I should see the THICKNESS of the band and how tall any setting/medallion rises above it. The front face of any medallion/decoration should NOT be visible — only the thin edge. If I can clearly see the front decorative face, this is NOT a side view. Answer only YES or NO."
        },
    ]

    validated_urls = []

    for view in views:
        logger.info(f"=== Generando vista {view['name']} ===")

        view_url = None
        generated_url = None

        for attempt in range(3):
            # Generar la imagen con Text-to-Image
            # Usamos el prompt descriptivo de la joya + instrucciones de ángulo
            # Cortamos el prompt base para que quepa con las instrucciones de ángulo
            base = prompt[:200]  # Máx 200 chars del prompt base
            full_prompt = f"{base}. {view['prompt_suffix']}"
            if len(full_prompt) > 600:
                full_prompt = full_prompt[:597] + "..."

            logger.info(f"Vista {view['name']} intento {attempt+1}, prompt: {full_prompt[:100]}...")

            # Generar con Text-to-Image
            payload = {
                "ai_model": "nano-banana-pro",
                "prompt": full_prompt,
                "generate_multi_view": False,
            }

            async with httpx.AsyncClient(timeout=120.0) as client:
                resp = await client.post(
                    "https://api.meshy.ai/openapi/v1/text-to-image",
                    headers=headers,
                    json=payload,
                )

                if resp.status_code not in (200, 201, 202):
                    logger.error(f"Meshy error: {resp.text}")
                    continue

                task_id = resp.json()["result"]

                # Polling
                import time as time_module
                start = time_module.time()
                generated_url = None
                while time_module.time() - start < 120:
                    status_resp = await client.get(
                        f"https://api.meshy.ai/openapi/v1/text-to-image/{task_id}",
                        headers=headers,
                    )
                    task = status_resp.json()
                    if task["status"] == "SUCCEEDED":
                        urls = task.get("image_urls", [])
                        if urls:
                            generated_url = urls[0]
                        break
                    if task["status"] in ("FAILED", "EXPIRED", "CANCELED"):
                        break
                    await asyncio.sleep(3)

                if not generated_url:
                    logger.error(f"Vista {view['name']} intento {attempt+1} falló en generación")
                    continue

            # VALIDAR con Claude Vision
            logger.info(f"Validando vista {view['name']} con Claude Vision...")
            try:
                # Descargar la imagen generada para enviarla a Claude
                async with httpx.AsyncClient(timeout=30.0) as dl_client:
                    img_resp = await dl_client.get(generated_url)
                    if img_resp.status_code != 200:
                        logger.error(f"No se pudo descargar imagen para validar")
                        view_url = generated_url  # Usar sin validar
                        break

                    import base64 as b64_module
                    img_b64 = b64_module.b64encode(img_resp.content).decode("utf-8")

                validation = anthropic_client.messages.create(
                    model="claude-sonnet-4-5",
                    max_tokens=100,
                    messages=[{
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {"type": "base64", "media_type": "image/jpeg", "data": img_b64},
                            },
                            {"type": "text", "text": view["validation"]},
                        ],
                    }],
                )

                answer = validation.content[0].text.strip().upper()
                logger.info(f"Validación {view['name']}: {answer[:80]}")

                if answer.startswith("YES"):
                    view_url = generated_url
                    logger.info(f"Vista {view['name']} APROBADA en intento {attempt+1}")
                    break
                else:
                    logger.info(f"Vista {view['name']} RECHAZADA en intento {attempt+1}: {answer[:80]}")
                    # Siguiente intento con prompt más agresivo
                    continue

            except Exception as e:
                logger.error(f"Error validando: {e}")
                view_url = generated_url  # Usar sin validar si Claude falla
                break

        # Si después de 3 intentos no se validó, usar la última generada
        if not view_url and generated_url:
            view_url = generated_url
            logger.warning(f"Vista {view['name']} no validada, usando última generada")

        if view_url:
            validated_urls.append(view_url)
            logger.info(f"Vista {view['name']} final: {view_url[:60]}...")

    if not validated_urls:
        return JSONResponse(status_code=500, content={"error": "No se generó ninguna vista"})

    return {"image_urls": validated_urls}

@app.get("/supported-formats")
async def get_supported_formats():
    return {
        "export_formats": ["obj", "stl", "step", "3dm", "fbx", "iges", "gltf"],
        "jewelry_types": ["ring", "earring", "pendant", "bracelet"],
        "metal_types": list(settings.METAL_TYPES.keys()),
        "stone_types": list(settings.STONE_TYPES.keys()),
        "setting_styles": list(settings.SETTING_STYLES.keys()),
        "finish_types": list(settings.FINISH_TYPES.keys())
    }

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )