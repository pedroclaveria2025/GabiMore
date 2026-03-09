#!/usr/bin/env python3
from fastapi import FastAPI, File, UploadFile, HTTPException, WebSocket, WebSocketDisconnect, BackgroundTasks, Form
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

@app.get("/api/download/{job_id}/{filename}")
async def download_file(job_id: str, filename: str):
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
    """Lista todos los modelos 3D generados desde la API de Meshy"""
    import httpx
    from datetime import datetime
    import os

    models = []

    # Obtener API key de Meshy - usar la key conocida si no está en env
    meshy_api_key = os.getenv("MESHY_API_KEY", "msy_CF5sFs1HKjhvsb9z5IfddHbPNWrpD4gmQNVQ")

    logger.info(f"[list-models] MESHY_API_KEY configured: {bool(meshy_api_key)}")
    logger.info(f"[list-models] API Key starts with: {meshy_api_key[:20] if meshy_api_key else 'None'}...")

    if not meshy_api_key:
        logger.warning("[list-models] No MESHY_API_KEY found, returning empty list")
        return {"models": [], "total": 0}

    # Siempre intentar obtener de Meshy API primero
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
                            "progress": task.get("progress", 100)
                        })

                logger.info(f"[list-models] Returning {len(models)} SUCCEEDED models from Meshy")
            else:
                logger.error(f"[list-models] Meshy API error: {response.status_code}")
                logger.error(f"[list-models] Response: {response.text[:500]}")

    except Exception as e:
        logger.error(f"[list-models] Exception fetching from Meshy API: {e}")
        import traceback
        logger.error(traceback.format_exc())

    # Ya vienen ordenados de la API, pero asegurarnos
    models.sort(key=lambda x: x.get("created_at", ""), reverse=True)

    return {"models": models[:20], "total": len(models)}  # Limitar a 20 modelos más recientes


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

        # Usar el nuevo método optimizado que selecciona la mejor imagen
        result = await generator.generate_3d(image_urls)

        if not result.get("model_url"):
            return JSONResponse(status_code=500, content={"error": "Tripo no generó modelo"})

        # Descargar el GLB desde Tripo para servirlo localmente
        import uuid
        job_id = str(uuid.uuid4())[:8]
        output_dir = f"/tmp/gabimore_{job_id}"
        os.makedirs(output_dir, exist_ok=True)

        async with httpx.AsyncClient(timeout=120.0) as client:
            model_resp = await client.get(result["model_url"])
            if model_resp.status_code == 200:
                glb_path = f"{output_dir}/model.glb"
                with open(glb_path, "wb") as f:
                    f.write(model_resp.content)

        return {
            "model_url": f"/api/download/{job_id}/model.glb",
            "tripo_model_url": result["model_url"],
            "rendered_image_url": result.get("rendered_image_url", ""),
            "task_id": result["task_id"],
            "job_id": job_id,
        }

    except Exception as e:
        logger.error(f"Error en generate-3d-tripo: {e}")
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

@app.post("/api/generate-multi-view")
async def generate_multi_view(request: dict):
    """
    Genera 3 vistas diferentes de una imagen existente con ángulos específicos.
    Cada vista usa una llamada separada a Image-to-Image para garantizar ángulos únicos.
    """
    try:
        image_url = request.get("image_url", "")
        prompt_base = request.get("prompt", "")

        if not image_url:
            return JSONResponse(status_code=400, content={"error": "image_url requerida"})

        if not prompt_base:
            return JSONResponse(status_code=400, content={"error": "prompt requerido"})

        meshy_key = os.getenv("MESHY_API_KEY", "")
        if not meshy_key:
            return JSONResponse(status_code=500, content={"error": "MESHY_API_KEY no configurada"})

        headers = {
            "Authorization": f"Bearer {meshy_key}",
            "Content-Type": "application/json",
        }

        # 3 ángulos técnicos específicos para joyería
        angle_prompts = [
            # TOP VIEW — Vista cenital, mirando directamente desde arriba hacia abajo
            "Exact same jewelry piece photographed from directly above, perfectly centered top-down bird's eye view looking straight down at the piece. The camera is positioned directly overhead pointing downward at 90 degrees. Show the full outline and top surface of the piece. Keep all design details, materials, colors and proportions 100% identical to the reference image. Clean white background, studio lighting, sharp focus, 8K, no text no watermark",

            # FRONT VIEW — Vista frontal, mirando de frente
            "Exact same jewelry piece photographed from a direct front-facing view at eye level. The camera is positioned straight in front of the piece, perfectly centered. Show the front face and profile width of the piece. Keep all design details, materials, colors and proportions 100% identical to the reference image. Clean white background, studio lighting, sharp focus, 8K, no text no watermark",

            # RIGHT VIEW — Vista lateral derecha, perfil
            "Exact same jewelry piece photographed from the right side profile view at eye level. The camera is positioned at exactly 90 degrees to the right side, showing the side thickness and profile silhouette. Keep all design details, materials, colors and proportions 100% identical to the reference image. Clean white background, studio lighting, sharp focus, 8K, no text no watermark",
        ]

        generated_urls = []

        logger.info(f"Generando 3 vistas específicas desde imagen base: {image_url}")

        # Convertir image_url a base64 data URI si es una URL localhost
        data_uri = None
        logger.info(f"Detectando tipo de URL: {image_url[:50]}")
        if image_url.startswith("http://localhost:8000/api/download/"):
            logger.info("URL es localhost - intentando conversión a base64")
            try:
                # Extraer el job_id y filename de la URL
                url_parts = image_url.split("/")
                job_id = url_parts[-2]
                filename = url_parts[-1]
                # Corregir la ruta - la imagen está en /tmp/gabimore_{job_id}/
                file_path = f"/tmp/gabimore_{job_id}/{filename}"

                if os.path.exists(file_path):
                    with open(file_path, "rb") as f:
                        image_data = f.read()

                    # Detectar el tipo de imagen
                    if filename.lower().endswith('.png'):
                        mime_type = "image/png"
                    elif filename.lower().endswith(('.jpg', '.jpeg')):
                        mime_type = "image/jpeg"
                    else:
                        mime_type = "image/png"  # default

                    encoded_data = base64.b64encode(image_data).decode('utf-8')
                    data_uri = f"data:{mime_type};base64,{encoded_data}"
                    logger.info(f"Convertida imagen local a data URI: {len(encoded_data)} chars")
            except Exception as e:
                logger.error(f"Error convirtiendo imagen a base64: {e}")
                # Fallback a URL original
                data_uri = image_url
        else:
            data_uri = image_url

        async with httpx.AsyncClient(timeout=120.0) as client:
            for i, angle_prompt in enumerate(angle_prompts):
                # Crear task para cada ángulo
                payload = {
                    "reference_image_urls": [data_uri],
                    "prompt": angle_prompt[:600],
                    "ai_model": "nano-banana-pro",
                    "art_style": "realistic",
                    "negative_prompt": "different jewelry, inconsistent design, multiple objects, distorted"
                }

                logger.info(f"Generando vista {i+1}/3: {angle_prompt[:50]}...")
                logger.info(f"Payload enviado: {payload}")

                response = await client.post(
                    "https://api.meshy.ai/openapi/v1/image-to-image",
                    headers=headers,
                    json=payload,
                )

                logger.info(f"Status code: {response.status_code}")
                logger.info(f"Response: {response.text}")

                if response.status_code not in [200, 202]:
                    error_text = response.text
                    logger.error(f"Error generando vista {i+1}: {error_text}")
                    continue

                task_id = response.json()["result"]

                # Polling para esta vista
                start = time.time()
                while True:
                    if time.time() - start > 120:
                        logger.error(f"Timeout para vista {i+1} después de 120s")
                        break

                    status_resp = await client.get(
                        f"https://api.meshy.ai/openapi/v1/image-to-image/{task_id}",
                        headers=headers,
                    )

                    if status_resp.status_code != 200:
                        logger.error(f"Error consultando status vista {i+1}")
                        break

                    task = status_resp.json()
                    status = task.get("status", "UNKNOWN")
                    logger.info(f"Vista {i+1}: {status}")

                    if status == "SUCCEEDED":
                        # Log completo para debug
                        logger.info(f"Vista {i+1} task completo: {task}")

                        # Intentar múltiples campos posibles
                        result_url = task.get("result", "")
                        image_urls = task.get("image_urls", [])

                        if image_urls and len(image_urls) > 0:
                            result_url = image_urls[0]  # Tomar la primera imagen
                            logger.info(f"Vista {i+1} usando image_urls[0]: {result_url}")
                        elif result_url:
                            logger.info(f"Vista {i+1} usando result: {result_url}")

                        if result_url:
                            generated_urls.append(result_url)
                            logger.info(f"Vista {i+1} completada: {result_url}")
                        else:
                            logger.error(f"Vista {i+1}: No se encontró URL en task: {task}")
                        break

                    elif status in ("FAILED", "EXPIRED", "CANCELED"):
                        error_info = task.get("task_error", {})
                        logger.error(f"Vista {i+1} falló: {error_info}")
                        break

                    await asyncio.sleep(3)

        if not generated_urls:
            return JSONResponse(status_code=500, content={"error": "No se generó ninguna vista multi-ángulo"})

        logger.info(f"Multi-view completado: {len(generated_urls)} vistas únicas generadas")
        return {"image_urls": generated_urls}

    except Exception as e:
        logger.error(f"Error en generate-multi-view: {e}")
        return JSONResponse(status_code=500, content={"error": str(e)})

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