from pathlib import Path
from typing import Dict, Any

class Settings:
    PROJECT_NAME = "GabiMore"
    VERSION = "0.1.0"

    BASE_DIR = Path(__file__).parent
    UPLOAD_DIR = BASE_DIR / "uploads"
    EXPORT_DIR = BASE_DIR / "exports"
    TEMP_DIR = BASE_DIR / "temp"
    MODELS_DIR = BASE_DIR.parent / "models"
    ASSETS_DIR = BASE_DIR.parent / "assets"

    for dir_path in [UPLOAD_DIR, EXPORT_DIR, TEMP_DIR]:
        dir_path.mkdir(parents=True, exist_ok=True)

    METAL_TYPES = {
        "oro_blanco_18k": {
            "name": "Oro Blanco 18K",
            "millesimal": 750,
            "density": 15.71,
            "alloys": ["Paladio", "Níquel", "Plata"],
            "default_alloy": "Paladio",
            "display": "ORO BLANCO 18K (750) CON PALADIO"
        },
        "oro_amarillo_18k": {
            "name": "Oro Amarillo 18K",
            "millesimal": 750,
            "density": 15.58,
            "alloys": ["Plata", "Cobre"],
            "default_alloy": "Plata y Cobre",
            "display": "ORO AMARILLO 18K (750)"
        },
        "oro_rosa_18k": {
            "name": "Oro Rosa 18K",
            "millesimal": 750,
            "density": 15.18,
            "alloys": ["Cobre", "Plata"],
            "default_alloy": "Cobre",
            "display": "ORO ROSA 18K (750) CON COBRE"
        },
        "platino_950": {
            "name": "Platino 950",
            "millesimal": 950,
            "density": 20.70,
            "alloys": ["Rutenio", "Iridio", "Cobalto"],
            "default_alloy": "Rutenio",
            "display": "PLATINO 950 CON RUTENIO"
        },
        "plata_925": {
            "name": "Plata 925",
            "millesimal": 925,
            "density": 10.36,
            "alloys": ["Cobre"],
            "default_alloy": "Cobre",
            "display": "PLATA 925"
        }
    }

    STONE_TYPES = {
        "diamond": {
            "name": "Diamante",
            "density": 3.52,
            "refractive_index": 2.42,
            "default_color": "G-H",
            "default_clarity": "VS1"
        },
        "ruby": {
            "name": "Rubí",
            "density": 4.00,
            "refractive_index": 1.77
        },
        "sapphire": {
            "name": "Zafiro",
            "density": 4.00,
            "refractive_index": 1.77
        },
        "emerald": {
            "name": "Esmeralda",
            "density": 2.76,
            "refractive_index": 1.58
        }
    }

    STONE_DIMENSIONS = {
        "round_brilliant": {
            0.25: 4.1, 0.33: 4.4, 0.50: 5.2, 0.75: 5.9,
            1.00: 6.5, 1.25: 6.9, 1.50: 7.4, 2.00: 8.2,
            3.00: 9.3, 4.00: 10.2, 5.00: 11.0,
        },
        "princess": {
            0.25: 3.5, 0.50: 4.2, 0.75: 4.8, 1.00: 5.5,
            1.50: 6.2, 2.00: 7.0,
        },
        "oval": {
            0.50: (6.0, 4.0), 1.00: (7.7, 5.7), 1.50: (8.5, 6.5),
            2.00: (9.0, 7.0),
        },
    }

    RING_SIZES = {
        3: 14.0, 3.5: 14.4, 4: 14.8, 4.5: 15.2, 5: 15.7,
        5.5: 16.1, 6: 16.5, 6.5: 16.9, 7: 17.3, 7.5: 17.7,
        8: 18.1, 8.5: 18.5, 9: 18.9, 9.5: 19.4, 10: 19.8,
        10.5: 20.2, 11: 20.6, 11.5: 21.0, 12: 21.4, 12.5: 21.8,
        13: 22.2,
    }

    SETTING_STYLES = {
        "prong_4_round": {"name": "4 Garras Redondeadas", "min_stone_mm": 3.0},
        "prong_4_pointed": {"name": "4 Garras en Punta", "min_stone_mm": 3.0},
        "prong_6_round": {"name": "6 Garras Redondeadas", "min_stone_mm": 4.0},
        "prong_6_pointed": {"name": "6 Garras en Punta", "min_stone_mm": 4.0},
        "bezel_full": {"name": "Bisel Completo", "min_stone_mm": 2.0},
        "bezel_half": {"name": "Medio Bisel", "min_stone_mm": 2.0},
        "channel": {"name": "Canal", "min_stone_mm": 1.5},
        "pave": {"name": "Pavé", "min_stone_mm": 0.8},
        "tension": {"name": "Tensión", "min_stone_mm": 4.0},
        "invisible": {"name": "Invisible", "min_stone_mm": 2.0},
        "cathedral": {"name": "Catedral", "min_stone_mm": 3.5},
    }

    FINISH_TYPES = {
        "pulido_espejo": "Pulido Espejo",
        "pulido_satinado": "Pulido Satinado",
        "mate": "Mate",
        "cepillado": "Cepillado",
        "martillado": "Martillado",
        "arenado": "Arenado",
        "rodio": "Baño de Rodio",
        "mixto": "Mixto (Pulido + Mate)",
    }

settings = Settings()