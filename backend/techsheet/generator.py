import os
from pathlib import Path
from datetime import datetime
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, Image
from reportlab.graphics.shapes import Drawing, Line, Rect, String
from reportlab.graphics import renderPDF
from reportlab.pdfgen import canvas
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
import logging
from typing import Dict, Any, Optional

from config import settings
from modeling.ring_builder import RingBuilder
from techsheet.renderer import ViewRenderer

logger = logging.getLogger(__name__)

class TechSheetGenerator:
    def __init__(self):
        self.ring_builder = RingBuilder()
        self.view_renderer = ViewRenderer()
        self.page_width = A4[0]
        self.page_height = A4[1]

    async def generate(
        self,
        model_id: str,
        project_name: str,
        reference: str,
        designer_name: str = "GabiMore",
        include_renders: bool = True
    ) -> str:
        try:
            model_data = self.ring_builder.get_model(model_id)
            if not model_data:
                raise ValueError(f"Modelo {model_id} no encontrado")

            pdf_dir = settings.EXPORT_DIR / model_id
            pdf_dir.mkdir(parents=True, exist_ok=True)

            pdf_path = pdf_dir / f"{reference}_ficha_tecnica.pdf"

            self._create_pdf(pdf_path, model_data, project_name, reference, designer_name)

            logger.info(f"Ficha técnica generada en {pdf_path}")
            return str(pdf_path)

        except Exception as e:
            logger.error(f"Error generando ficha técnica: {e}")
            raise

    def _create_pdf(
        self,
        pdf_path: Path,
        model_data: Dict[str, Any],
        project_name: str,
        reference: str,
        designer_name: str
    ):
        c = canvas.Canvas(str(pdf_path), pagesize=A4)

        self._draw_header(c, project_name, reference, model_data)

        self._draw_views_section(c, model_data)

        self._draw_materials_table(c, model_data)

        self._draw_footer(c, designer_name)

        c.save()

    def _draw_header(self, c: canvas.Canvas, project_name: str, reference: str, model_data: Dict[str, Any]):
        c.setFillColorRGB(0.95, 0.95, 0.95)
        c.rect(0, self.page_height - 80*mm, self.page_width, 80*mm, fill=1)

        c.setFillColorRGB(0.2, 0.2, 0.2)
        c.setFont("Helvetica-Bold", 16)
        c.drawString(20*mm, self.page_height - 20*mm, "FICHA TÉCNICA DE ALTA JOYERÍA")

        c.setFont("Helvetica-Bold", 20)
        c.drawString(20*mm, self.page_height - 35*mm, project_name.upper())

        c.setLineWidth(1)
        c.line(20*mm, self.page_height - 40*mm, self.page_width - 20*mm, self.page_height - 40*mm)

        header_data = [
            ["REFERENCIA:", reference],
            ["METAL:", self._get_metal_display(model_data.get("metal_type", "oro_blanco_18k"))],
            ["PIEDRA PRINCIPAL:", self._get_stone_display(model_data)]
        ]

        y_pos = self.page_height - 55*mm
        col_width = (self.page_width - 40*mm) / 3

        c.setFont("Helvetica-Bold", 10)
        for i, (label, value) in enumerate(header_data):
            x_pos = 20*mm + i * col_width
            c.drawString(x_pos, y_pos, label)
            c.setFont("Helvetica", 10)
            c.drawString(x_pos, y_pos - 5*mm, value)
            c.setFont("Helvetica-Bold", 10)

    def _draw_views_section(self, c: canvas.Canvas, model_data: Dict[str, Any]):
        views_y = self.page_height - 100*mm

        c.setFillColorRGB(0.98, 0.98, 0.98)

        c.rect(20*mm, views_y - 60*mm, self.page_width - 40*mm, 60*mm, fill=1, stroke=1)
        c.setFillColorRGB(0.2, 0.2, 0.2)
        c.setFont("Helvetica-Bold", 12)
        c.drawCentredString(self.page_width/2, views_y - 10*mm, "VISTA SUPERIOR (TOP VIEW)")

        self._draw_dimensions(c, 20*mm, views_y - 55*mm, self.page_width - 40*mm, 40*mm, model_data, "top")

        c.rect(20*mm, views_y - 130*mm, (self.page_width - 50*mm)/2, 60*mm, fill=1, stroke=1)
        c.setFont("Helvetica-Bold", 10)
        c.drawString(25*mm, views_y - 75*mm, "VISTA LATERAL")
        c.drawString(25*mm, views_y - 80*mm, "(RIGHT VIEW)")

        self._draw_dimensions(c, 20*mm, views_y - 125*mm, (self.page_width - 50*mm)/2, 40*mm, model_data, "side")

        right_x = 20*mm + (self.page_width - 50*mm)/2 + 10*mm
        c.rect(right_x, views_y - 130*mm, (self.page_width - 50*mm)/2, 60*mm, fill=1, stroke=1)
        c.setFont("Helvetica-Bold", 10)
        c.drawString(right_x + 5*mm, views_y - 75*mm, "PERSPECTIVA")
        c.drawString(right_x + 5*mm, views_y - 80*mm, "(PERSPECTIVE VIEW)")

        self._draw_perspective_placeholder(c, right_x, views_y - 125*mm, (self.page_width - 50*mm)/2, 40*mm)

    def _draw_dimensions(self, c: canvas.Canvas, x: float, y: float, width: float, height: float,
                        model_data: Dict[str, Any], view: str):
        c.setLineWidth(0.5)
        c.setStrokeColorRGB(0.3, 0.3, 0.3)

        if view == "top":
            dims = model_data.get("dimensions", {})
            inner_d = dims.get("inner_diameter", 17.3)
            outer_d = dims.get("outer_diameter", 21.3)

            center_x = x + width/2
            center_y = y + height/2

            scale = min(width, height) / (outer_d * 1.5 * mm)

            c.circle(center_x, center_y, inner_d/2 * mm * scale, stroke=1, fill=0)
            c.circle(center_x, center_y, outer_d/2 * mm * scale, stroke=1, fill=0)

            c.setFont("Helvetica", 8)
            c.line(center_x - outer_d/2 * mm * scale, center_y,
                  center_x + outer_d/2 * mm * scale, center_y)
            c.drawCentredString(center_x, center_y - outer_d/2 * mm * scale - 5*mm,
                              f"← {outer_d:.1f}mm →")

            ring_size = model_data.get("ring_size", 7)
            c.drawCentredString(center_x, center_y + outer_d/2 * mm * scale + 5*mm,
                              f"TALLA: {ring_size} US / {inner_d:.1f}mm")

        elif view == "side":
            dims = model_data.get("dimensions", {})
            band_width = dims.get("band_width", 2.5)
            total_height = dims.get("total_height", 8.3)

            center_x = x + width/2
            center_y = y + height/2

            rect_width = band_width * mm * 3
            rect_height = total_height * mm * 3

            c.rect(center_x - rect_width/2, center_y - rect_height/2,
                  rect_width, rect_height, stroke=1, fill=0)

            c.setFont("Helvetica", 8)
            c.line(center_x - rect_width/2 - 3*mm, center_y - rect_height/2,
                  center_x - rect_width/2 - 3*mm, center_y + rect_height/2)
            c.drawString(center_x - rect_width/2 - 15*mm, center_y,
                        f"↕ {total_height:.1f}mm")

            c.line(center_x - rect_width/2, center_y - rect_height/2 - 3*mm,
                  center_x + rect_width/2, center_y - rect_height/2 - 3*mm)
            c.drawCentredString(center_x, center_y - rect_height/2 - 7*mm,
                              f"← {band_width:.1f}mm →")

    def _draw_perspective_placeholder(self, c: canvas.Canvas, x: float, y: float, width: float, height: float):
        c.setFillColorRGB(0.9, 0.9, 0.9)
        c.rect(x + 10*mm, y + 5*mm, width - 20*mm, height - 10*mm, fill=1, stroke=0)

        c.setFillColorRGB(0.5, 0.5, 0.5)
        c.setFont("Helvetica", 10)
        c.drawCentredString(x + width/2, y + height/2, "[Render 3D]")

    def _draw_materials_table(self, c: canvas.Canvas, model_data: Dict[str, Any]):
        table_y = self.page_height - 250*mm

        c.setFillColorRGB(0.95, 0.95, 0.95)
        c.rect(20*mm, table_y - 40*mm, self.page_width - 40*mm, 40*mm, fill=1, stroke=1)

        c.setFillColorRGB(0.2, 0.2, 0.2)
        c.setFont("Helvetica-Bold", 12)
        c.drawString(25*mm, table_y - 10*mm, "DATOS DE MATERIALES Y ENGASTE")

        c.setLineWidth(0.5)
        c.line(20*mm, table_y - 15*mm, self.page_width - 20*mm, table_y - 15*mm)

        col_width = (self.page_width - 40*mm) / 3
        headers = ["METALES", "PIEDRA", "ENGASTE"]

        c.setFont("Helvetica-Bold", 10)
        for i, header in enumerate(headers):
            x_pos = 20*mm + i * col_width + 5*mm
            c.drawString(x_pos, table_y - 22*mm, header)

        c.setFont("Helvetica", 9)

        metal_info = self._get_metal_info(model_data)
        c.drawString(25*mm, table_y - 28*mm, metal_info["display"])
        c.drawString(25*mm, table_y - 33*mm, f"{model_data.get('weight', 0):.1f}g est.")

        stone_info = self._get_stone_info(model_data)
        stone_x = 20*mm + col_width + 5*mm
        c.drawString(stone_x, table_y - 28*mm, stone_info["type"])
        c.drawString(stone_x, table_y - 33*mm, f"{stone_info['carats']}ct")

        setting_info = self._get_setting_info(model_data)
        setting_x = 20*mm + 2 * col_width + 5*mm
        c.drawString(setting_x, table_y - 28*mm, f"Estilo: {setting_info['style']}")
        c.drawString(setting_x, table_y - 33*mm, f"Acabado: {setting_info['finish']}")

    def _draw_footer(self, c: canvas.Canvas, designer_name: str):
        c.setFont("Helvetica", 8)
        c.setFillColorRGB(0.5, 0.5, 0.5)

        footer_y = 20*mm
        c.drawString(20*mm, footer_y, f"Fecha: {datetime.now().strftime('%d/%m/%Y')}")
        c.drawCentredString(self.page_width/2, footer_y, f"Diseñador: {designer_name}")
        c.drawRightString(self.page_width - 20*mm, footer_y, "Rev: 01")

    def _get_metal_display(self, metal_type: str) -> str:
        metal = settings.METAL_TYPES.get(metal_type, {})
        return metal.get("display", "ORO BLANCO 18K (750)")

    def _get_stone_display(self, model_data: Dict[str, Any]) -> str:
        stone_type = model_data.get("stone_type", "diamond")
        stone = settings.STONE_TYPES.get(stone_type, {})
        carats = model_data.get("stone_carats", 0.5)
        return f"{stone.get('name', 'Diamante')} {carats}ct"

    def _get_metal_info(self, model_data: Dict[str, Any]) -> Dict[str, Any]:
        metal_type = model_data.get("metal_type", "oro_blanco_18k")
        metal = settings.METAL_TYPES.get(metal_type, {})
        return {
            "display": metal.get("name", "Oro Blanco 18K"),
            "millesimal": metal.get("millesimal", 750),
            "alloy": metal.get("default_alloy", "Paladio")
        }

    def _get_stone_info(self, model_data: Dict[str, Any]) -> Dict[str, Any]:
        stone_type = model_data.get("stone_type", "diamond")
        stone = settings.STONE_TYPES.get(stone_type, {})
        return {
            "type": stone.get("name", "Diamante"),
            "carats": model_data.get("stone_carats", 0.5),
            "color": stone.get("default_color", "G-H"),
            "clarity": stone.get("default_clarity", "VS1")
        }

    def _get_setting_info(self, model_data: Dict[str, Any]) -> Dict[str, Any]:
        setting_style = model_data.get("setting_style", "prong_4_round")
        setting = settings.SETTING_STYLES.get(setting_style, {})
        finish_type = model_data.get("finish_type", "pulido_espejo")
        finish = settings.FINISH_TYPES.get(finish_type, "Pulido Espejo")
        return {
            "style": setting.get("name", "4 Garras Redondeadas"),
            "finish": finish
        }