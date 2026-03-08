# GabiMore - Sistema de Diseño de Joyería 3D

Sistema profesional para transformar imágenes 2D de joyería en modelos 3D paramétricos de alta fidelidad y generar fichas técnicas de alta joyería.

## Características

- 🖼️ **Análisis de Imagen**: Clasificación automática del tipo de joya (anillo, pendiente, colgante, pulsera)
- 🔷 **Modelado 3D Paramétrico**: Generación de modelos 3D editables usando CadQuery
- 📐 **Exportación Multi-formato**: OBJ, STL, STEP, 3DM, FBX, IGES, glTF
- 📄 **Fichas Técnicas Profesionales**: Generación automática de PDF con vistas ortográficas y datos técnicos
- 💎 **Biblioteca de Piedras**: Catálogo de cortes y tallas estándar
- 🔧 **Tipos de Engaste**: Garras, bisel, pavé, canal, tensión, invisible

## Instalación

### Requisitos
- Python 3.11+
- Node.js 18+
- npm o yarn

### Backend (Python)
```bash
cd backend
python -m venv venv
source venv/bin/activate  # En Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Frontend (Electron/React)
```bash
cd frontend
npm install
```

## Desarrollo

### Iniciar Backend
```bash
cd backend
python main.py
```
El servidor FastAPI estará disponible en http://localhost:8000

### Iniciar Frontend
```bash
cd frontend
npm run dev
```

## Estructura del Proyecto

```
gabimore/
├── backend/         # Servidor FastAPI y procesamiento
├── frontend/        # Interfaz Electron/React
├── models/          # Modelos IA pre-entrenados
├── assets/          # Recursos (geometrías base, perfiles)
└── tests/           # Tests unitarios
```

## API Endpoints

- `GET /health` - Health check
- `POST /analyze` - Analizar imagen y clasificar tipo de joya
- `POST /generate` - Generar modelo 3D desde parámetros
- `POST /export` - Exportar modelo a formato específico
- `POST /techsheet` - Generar ficha técnica PDF

## Licencia

Proprietary - Todos los derechos reservados