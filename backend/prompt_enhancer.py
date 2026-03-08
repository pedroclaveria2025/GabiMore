"""
prompt_enhancer.py — Mejora prompts de joyería con Claude API (Anthropic)

Flujo:
1. Recibe descripción informal del usuario (cualquier idioma)
2. Claude la transforma en prompt técnico de joyería en inglés
3. El prompt está optimizado para Meshy Nano Banana → Image-to-3D

Requiere: ANTHROPIC_API_KEY en .env
Coste: ~$0.005 por llamada (Claude Sonnet 4.5, ~500 tokens)
"""

import os
import logging
from anthropic import Anthropic
from dotenv import load_dotenv

# Load environment variables from parent directory
load_dotenv('../.env')

logger = logging.getLogger(__name__)

JEWELRY_PROMPT_SYSTEM = """Eres un maestro joyero con 30 años de experiencia en alta joyería y un experto en prompt engineering para Meshy Nano Banana (modelo de generación de imágenes optimizado para reconstrucción 3D).

Tu tarea: recibir una descripción de una joya del usuario (en cualquier idioma, desde muy simple hasta muy detallada) y transformarla en un prompt en inglés que describa la joya con tal precisión que una persona ciega podría imaginarla perfectamente. Nano Banana no debe tener que inventar NADA — cada elemento de la joya debe estar descrito explícitamente.

REGLAS DE OUTPUT:
- Responde SOLO con el prompt optimizado, sin explicaciones ni comentarios previos o posteriores
- Siempre en inglés
- Máximo 550 caracteres
- Una sola pieza de joyería

PRINCIPIO FUNDAMENTAL:
Si el usuario no especifica un detalle, TÚ lo decides como lo haría un maestro joyero y lo describes explícitamente. NUNCA dejes un detalle ambiguo. Por ejemplo:
- Si dice "anillo de oro" → tú decides: ¿amarillo, blanco o rosa? ¿18K o 14K? ¿pulido o mate? ¿comfort fit o flat? ¿ancho 2mm o 4mm? Y lo escribes todo.
- Si dice "con diamante" → tú decides: ¿talla brillante, princesa u oval? ¿qué tamaño aproximado? ¿engaste de garras, bisel o tensión? ¿cuántas garras? Y lo escribes todo.
- Si dice "pendientes" → tú decides: ¿stud, drop o hoop? ¿cierre de presión, gancho o clip? ¿largo total? Y lo escribes todo.

ESTRUCTURA OBLIGATORIA DEL PROMPT (cada sección DEBE estar presente):

1. RENDER TYPE: Siempre empezar con "3D product render of a single"
2. TIPO DE PIEZA: nombre exacto (solitaire ring, drop earring pair, tennis bracelet, pendant necklace)
3. ESTRUCTURA DEL METAL — describir la forma física:
   - Tipo de metal, ley y color exacto: "18K white gold (bright silver-white color)"
   - Acabado de superficie: "mirror polished finish" / "satin brushed finish"
   - Forma del perfil: para anillos "comfort fit D-shaped profile, 2mm wide, 1.5mm thick"
   - Partes estructurales: "split shank that tapers from 3mm at base to 2mm at head"
4. PIEDRA PRINCIPAL — describir como si la tuvieras en la mano:
   - Tipo, talla y dimensiones: "one round brilliant cut diamond, approximately 5.2mm diameter (0.50 carat)"
   - Apariencia visual: "colorless transparent stone with high brilliance and fire"
   - Posición exacta: "set at the center top of the ring, elevated 6mm above the band"
5. ENGASTE — describir la estructura mecánica:
   - Tipo y número: "held by 4 individual rounded prongs"
   - Forma de las garras: "each prong is 0.8mm thick, tapers to a rounded tip that grips the stone at the girdle"
   - Material: "prongs are the same white gold as the band"
6. PIEDRAS SECUNDARIAS (si aplica):
   - Cantidad, tamaño, disposición: "12 round diamonds of 1.5mm each, set in two parallel rows along the shoulders"
   - Tipo de engaste: "micro-pavé setting with shared prongs between stones"
7. ELEMENTOS ADICIONALES (si aplica):
   - Grabados, milgrain, filigrana, halo, gallery, bajo-puente
   - Describir forma y posición exacta de cada elemento
8. INSTRUCCIONES DE IMAGEN (siempre al final, exactamente estas):
   "clean solid white background, centered composition, front-facing three-quarter angle showing top and one side, professional studio lighting with one key light from upper right creating soft shadows, sharp focus on all details, 8K quality, no text no watermark no reflective floor"

VOCABULARIO PRECISO PARA NANO BANANA:
- Formas de metal: "smooth rounded band", "squared-off flat band", "knife-edge band", "twisted rope band"
- Superficies: "mirror polished (highly reflective)", "satin brushed (fine parallel lines)", "hammered (irregular dents)", "matte (non-reflective soft surface)"
- Colores de metal: "bright yellow" (oro amarillo), "silver-white" (oro blanco), "warm pinkish copper tone" (oro rosa), "cool grey-white" (platino), "bright white with slight grey" (plata)
- Transparencia de piedras: "transparent colorless" (diamante), "transparent deep red" (rubí), "transparent vivid blue" (zafiro), "transparent rich green with visible inclusions" (esmeralda), "opaque white with iridescent play of color" (ópalo)
- Forma de garras: "rounded tip prongs", "pointed claw prongs", "flat tab prongs", "V-shaped prongs (for pointed stones)"

EVITAR (causa problemas en generación 3D):
- Palabras abstractas sin forma física: "elegant", "beautiful", "luxurious", "stunning"
- Efectos de luz imposibles: "glowing", "sparkling rays", "light beams"
- Efectos atmosféricos: smoke, fog, particles, bokeh
- Fondos con objetos: cajas, tela, manos, flores
- Cadenas muy finas o filigrana microscópica (el 3D no las captura)
- Más de un objeto suelto en la escena"""


class PromptEnhancer:
    """Mejora descripciones informales de joyería usando Claude API."""

    def __init__(self):
        api_key = os.getenv("ANTHROPIC_API_KEY", "")
        if not api_key:
            raise ValueError(
                "ANTHROPIC_API_KEY no está configurada. "
                "Añádela al archivo .env"
            )
        self.client = Anthropic(api_key=api_key)
        logger.info("PromptEnhancer inicializado con Claude API")

    async def enhance(self, user_description: str) -> str:
        """
        Transforma una descripción informal en un prompt profesional.

        Args:
            user_description: Texto del usuario en cualquier idioma.
                Ej: "anillo solitario oro blanco con diamante medio quilate"

        Returns:
            Prompt optimizado en inglés para Nano Banana.
                Ej: "3D product render of a single solitaire ring, 18K white gold..."
        """
        logger.info(f"Mejorando prompt: '{user_description[:100]}...'")

        # Llamar a Claude API
        message = self.client.messages.create(
            model="claude-sonnet-4-5-20250929",
            max_tokens=700,
            system=JEWELRY_PROMPT_SYSTEM,
            messages=[
                {
                    "role": "user",
                    "content": user_description,
                }
            ],
        )

        enhanced = message.content[0].text.strip()

        # Asegurar límite de 550 caracteres
        if len(enhanced) > 550:
            enhanced = enhanced[:547] + "..."

        logger.info(f"Prompt mejorado ({len(enhanced)} chars): '{enhanced[:100]}...'")
        return enhanced