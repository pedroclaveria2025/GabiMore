import axios from 'axios';

const API_BASE_URL = 'http://localhost:8000';

const api = axios.create({
  baseURL: API_BASE_URL,
  headers: {
    'Content-Type': 'application/json'
  }
});

interface AnalyzeResponse {
  jewelry_type: string;
  confidence: number;
  detected_features: any;
  view_angle: string;
  image_path?: string;  // Added to get the saved image path from backend
}

interface GenerateRequest {
  jewelry_type: string;
  parameters: any;
  metal_type: string;
  stone_type: string;
  stone_carats: number;
  ring_size?: number;
  setting_style: string;
  finish_type: string;
  image_path?: string;  // Added for real image-to-3D conversion
  use_ai_reconstruction?: boolean;  // Added to trigger AI pipeline
}

interface GenerateResponse {
  model_id: string;
  vertices: number;
  faces: number;
  estimated_weight: number;
  dimensions: any;
}

interface ExportRequest {
  model_id: string;
  format: string;
  include_stones: boolean;
  separate_components: boolean;
}

interface TechSheetRequest {
  model_id: string;
  project_name: string;
  reference: string;
  designer_name?: string;
  include_renders?: boolean;
}

export default {
  async healthCheck() {
    const response = await api.get('/health');
    return response.data;
  },

  async analyzeImage(formData: FormData): Promise<AnalyzeResponse> {
    const response = await api.post('/analyze', formData, {
      headers: {
        'Content-Type': 'multipart/form-data'
      }
    });
    return response.data;
  },

  async generateModel(request: GenerateRequest): Promise<GenerateResponse> {
    const response = await api.post('/generate', request);
    return response.data;
  },

  async exportModel(request: ExportRequest): Promise<Blob> {
    const response = await api.post('/export', request, {
      responseType: 'blob'
    });

    const url = window.URL.createObjectURL(new Blob([response.data]));
    const link = document.createElement('a');
    link.href = url;
    link.setAttribute('download', `model.${request.format}`);
    document.body.appendChild(link);
    link.click();
    link.remove();
    window.URL.revokeObjectURL(url);

    return response.data;
  },

  async generateTechSheet(request: TechSheetRequest): Promise<Blob> {
    const response = await api.post('/techsheet', request, {
      responseType: 'blob'
    });

    const url = window.URL.createObjectURL(new Blob([response.data]));
    const link = document.createElement('a');
    link.href = url;
    link.setAttribute('download', `${request.reference}_ficha_tecnica.pdf`);
    document.body.appendChild(link);
    link.click();
    link.remove();
    window.URL.revokeObjectURL(url);

    return response.data;
  },

  async getSupportedFormats() {
    const response = await api.get('/supported-formats');
    return response.data;
  },

  getModelUrl(modelId: string): string {
    return `${API_BASE_URL}/model/${modelId}`;
  }
};