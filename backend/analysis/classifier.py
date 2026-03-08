# classifier.py - Clasificador mejorado basado en CLIP y análisis de imagen
import cv2
import numpy as np
from PIL import Image
import io
from typing import Dict, Any, Tuple, Optional
import logging
import torch
from transformers import CLIPProcessor, CLIPModel

logger = logging.getLogger(__name__)

class JewelryClassifier:
    def __init__(self):
        self.jewelry_types = ["ring", "earring", "pendant", "bracelet"]
        self.view_angles = ["frontal", "lateral", "three_quarter", "top"]

        # Inicializar CLIP para clasificación zero-shot
        try:
            self.clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
            self.clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
            self.clip_labels = [
                "a ring", "an earring", "a pendant necklace",
                "a bracelet", "a brooch", "a watch"
            ]
            self.use_clip = True
            logger.info("CLIP model loaded successfully")
        except Exception as e:
            logger.warning(f"Could not load CLIP model: {e}. Using fallback classifier.")
            self.use_clip = False

    async def classify(self, image_data: bytes) -> Dict[str, Any]:
        try:
            image = Image.open(io.BytesIO(image_data))
            cv_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

            # Usar CLIP si está disponible
            if self.use_clip:
                jewelry_type, confidence = self._classify_with_clip(image)
            else:
                preprocessed = self._preprocess_image(cv_image)
                jewelry_type = self._detect_jewelry_type(preprocessed)
                confidence = self._calculate_confidence(preprocessed, jewelry_type)

            preprocessed = self._preprocess_image(cv_image)
            features = self._extract_features(preprocessed)
            view_angle = self._detect_view_angle(preprocessed)

            return {
                "type": jewelry_type,
                "confidence": confidence,
                "features": features,
                "view_angle": view_angle,
                "image_dimensions": {
                    "width": image.width,
                    "height": image.height
                }
            }
        except Exception as e:
            logger.error(f"Error en clasificación: {e}")
            raise

    def _classify_with_clip(self, image: Image.Image) -> Tuple[str, float]:
        """Clasificación usando CLIP para mejor precisión"""
        try:
            inputs = self.clip_processor(
                text=self.clip_labels,
                images=image.convert("RGB"),
                return_tensors="pt",
                padding=True
            )

            with torch.no_grad():
                outputs = self.clip_model(**inputs)
                probs = outputs.logits_per_image.softmax(dim=1)[0]

            results = {label: float(prob) for label, prob in zip(self.clip_labels, probs)}
            best = max(results, key=results.get)

            # Mapear a tipos internos de GabiMore
            type_map = {
                "a ring": "ring",
                "an earring": "earring",
                "a pendant necklace": "pendant",
                "a bracelet": "bracelet",
                "a brooch": "pendant",  # Mapear brooch a pendant
                "a watch": "bracelet"   # Mapear watch a bracelet
            }

            jewelry_type = type_map.get(best, "ring")
            confidence = results[best]

            logger.info(f"CLIP classification: {jewelry_type} with confidence {confidence:.3f}")
            return jewelry_type, confidence

        except Exception as e:
            logger.warning(f"CLIP classification failed: {e}, using fallback")
            # Fallback al método original
            preprocessed = self._preprocess_image(cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR))
            jewelry_type = self._detect_jewelry_type(preprocessed)
            confidence = self._calculate_confidence(preprocessed, jewelry_type)
            return jewelry_type, confidence

    def _preprocess_image(self, image: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        _, binary = cv2.threshold(blurred, 127, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        kernel = np.ones((3, 3), np.uint8)
        cleaned = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)

        return cleaned

    def _detect_jewelry_type(self, preprocessed: np.ndarray) -> str:
        contours, _ = cv2.findContours(preprocessed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            return "ring"

        largest_contour = max(contours, key=cv2.contourArea)

        perimeter = cv2.arcLength(largest_contour, True)
        area = cv2.contourArea(largest_contour)
        circularity = 4 * np.pi * area / (perimeter * perimeter) if perimeter > 0 else 0

        x, y, w, h = cv2.boundingRect(largest_contour)
        aspect_ratio = float(w) / h if h > 0 else 0

        hull = cv2.convexHull(largest_contour)
        hull_area = cv2.contourArea(hull)
        solidity = float(area) / hull_area if hull_area > 0 else 0

        if circularity > 0.7 and 0.8 < aspect_ratio < 1.2:
            return "ring"
        elif aspect_ratio > 2.0 or aspect_ratio < 0.5:
            if solidity > 0.8:
                return "earring"
            else:
                return "pendant"
        elif circularity < 0.3 and aspect_ratio > 3.0:
            return "bracelet"
        else:
            return "pendant"

    def _calculate_confidence(self, preprocessed: np.ndarray, jewelry_type: str) -> float:
        base_confidence = 0.75

        contours, _ = cv2.findContours(preprocessed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest_contour = max(contours, key=cv2.contourArea)
            hull = cv2.convexHull(largest_contour)
            hull_area = cv2.contourArea(hull)
            contour_area = cv2.contourArea(largest_contour)

            if hull_area > 0:
                solidity = contour_area / hull_area
                base_confidence += solidity * 0.15

        edges = cv2.Canny(preprocessed, 50, 150)
        edge_density = np.sum(edges > 0) / edges.size
        base_confidence += edge_density * 0.1

        return min(base_confidence, 0.99)

    def _extract_features(self, preprocessed: np.ndarray) -> Dict[str, Any]:
        features = {
            "has_center_stone": False,
            "has_side_stones": False,
            "symmetry_score": 0.0,
            "complexity_score": 0.0,
            "estimated_components": 1
        }

        contours, _ = cv2.findContours(preprocessed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if len(contours) > 1:
            areas = [cv2.contourArea(c) for c in contours]
            sorted_areas = sorted(areas, reverse=True)

            if len(sorted_areas) >= 2:
                if sorted_areas[1] / sorted_areas[0] > 0.1:
                    features["has_center_stone"] = True

            if len(sorted_areas) > 2:
                features["has_side_stones"] = True
                features["estimated_components"] = len(contours)

        if contours:
            largest = max(contours, key=cv2.contourArea)
            moments = cv2.moments(largest)

            if moments["m00"] != 0:
                cx = int(moments["m10"] / moments["m00"])
                cy = int(moments["m01"] / moments["m00"])

                h, w = preprocessed.shape
                left_half = preprocessed[:, :cx]
                right_half = preprocessed[:, cx:]

                if right_half.shape[1] > 0:
                    right_flipped = cv2.flip(right_half, 1)
                    min_width = min(left_half.shape[1], right_flipped.shape[1])
                    if min_width > 0:
                        diff = cv2.absdiff(
                            left_half[:, :min_width],
                            right_flipped[:, :min_width]
                        )
                        symmetry = 1.0 - (np.sum(diff) / (255.0 * diff.size))
                        features["symmetry_score"] = float(symmetry)

            perimeter = cv2.arcLength(largest, True)
            area = cv2.contourArea(largest)
            if area > 0:
                complexity = perimeter / (2 * np.sqrt(np.pi * area))
                features["complexity_score"] = min(complexity / 2.0, 1.0)

        return features

    def _detect_view_angle(self, preprocessed: np.ndarray) -> str:
        contours, _ = cv2.findContours(preprocessed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            return "frontal"

        largest = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest)
        aspect_ratio = w / h if h > 0 else 1

        ellipse_fitted = False
        if len(largest) >= 5:
            try:
                ellipse = cv2.fitEllipse(largest)
                (center, (MA, ma), angle) = ellipse
                ellipse_fitted = True
            except:
                pass

        if ellipse_fitted:
            if ma > 0 and MA > ma:
                eccentricity = np.sqrt(1 - (ma/MA)**2)
            else:
                eccentricity = 0

            if eccentricity < 0.3:
                return "top"
            elif 0.3 <= eccentricity < 0.7:
                if abs(angle - 90) < 30 or abs(angle - 270) < 30:
                    return "frontal"
                else:
                    return "three_quarter"
            else:
                return "lateral"
        else:
            if 0.9 <= aspect_ratio <= 1.1:
                return "top"
            elif aspect_ratio > 1.5 or aspect_ratio < 0.67:
                return "lateral"
            else:
                return "frontal"