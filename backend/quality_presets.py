"""
Presets de calidad para generación 3D con Meshy API.

MEJOR CALIDAD: Usa todos los recursos máximos de Meshy-6.
- Más polígonos (100K), topología quad, PBR completo
- Malla sin remesh (máxima precisión de Meshy-6)
- Coste: 30 créditos por generación
- Tiempo: ~2-4 minutos

ESTÁNDAR: Balance óptimo entre calidad y coste.
- Polígonos moderados (30K), topología triangle, PBR completo
- Malla con remesh (topología limpia, algo menos de detalle)
- Coste: 30 créditos por generación
- Tiempo: ~1-2 minutos
"""

QUALITY_PRESETS = {
    "best": {
        "name": "Mejor Calidad",
        "description": "Máxima calidad posible. Usa todos los recursos de Meshy-6 al máximo. Ideal para piezas finales y presentaciones a cliente.",
        "ai_model": "meshy-6",
        "target_polycount": 100000,
        "topology": "quad",
        "should_remesh": False,
        "enable_pbr": True,
        "should_texture": True,
        "symmetry_mode": "auto",
        "image_enhancement": True,
        "estimated_time": "2-4 min",
        "credits_cost": 30,
    },
    "standard": {
        "name": "Estándar",
        "description": "Balance óptimo calidad/velocidad. Bueno para iteraciones rápidas y exploración de diseños.",
        "ai_model": "meshy-6",
        "target_polycount": 30000,
        "topology": "triangle",
        "should_remesh": True,
        "enable_pbr": True,
        "should_texture": True,
        "symmetry_mode": "auto",
        "image_enhancement": True,
        "estimated_time": "1-2 min",
        "credits_cost": 30,
    },
}


def get_preset(quality: str) -> dict:
    """Devuelve el preset de calidad. Default: standard."""
    return QUALITY_PRESETS.get(quality, QUALITY_PRESETS["standard"])