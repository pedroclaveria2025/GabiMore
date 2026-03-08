import { create } from 'zustand';

interface AnalysisResult {
  jewelry_type: string;
  confidence: number;
  detected_features: any;
  view_angle: string;
}

interface Model {
  id: string;
  model_url?: string;
  vertices: number;
  faces: number;
  weight: number;
  dimensions: any;
  ai_generated?: boolean;
}

interface Parameters {
  jewelryType: string;
  metalType: string;
  stoneType: string;
  stoneCarats: number;
  ringSize: number;
  settingStyle: string;
  finishType: string;
  dimensions: {
    width: number;
    height: number;
    thickness: number;
  };
  estimatedWeight: number;
}

interface GeneratedModel {
  id: string;
  created_at: string;
  file_size: number;
  formats: string[];
  has_textures: boolean;
  glb_url: string;
  name?: string;  // NUEVO: nombre descriptivo generado por IA
  thumbnail_url?: string; // Añadido para consistencia con backend
}

interface Store {
  uploadedImage: string | null;
  analysisResult: AnalysisResult | null;
  currentModel: Model | null;
  currentProject: string | null;
  projects: any[];
  generatedModels: GeneratedModel[];
  parameters: Parameters;
  viewMode: string;

  setUploadedImage: (image: string | null) => void;
  setAnalysisResult: (result: AnalysisResult) => void;
  setCurrentModel: (model: Model) => void;
  setCurrentProject: (projectId: string) => void;
  setParameter: (key: keyof Parameters, value: any) => void;
  setViewMode: (mode: string) => void;
  loadGeneratedModels: () => Promise<void>;
  loadModelById: (modelId: string) => void;
}

const useStore = create<Store>((set, get) => ({
  uploadedImage: null,
  analysisResult: null,
  currentModel: null,
  currentProject: null,
  projects: [],
  generatedModels: [],
  parameters: {
    jewelryType: 'ring',
    metalType: 'oro_blanco_18k',
    stoneType: 'diamond',
    stoneCarats: 0.5,
    ringSize: 7,
    settingStyle: 'prong_4_round',
    finishType: 'pulido_espejo',
    dimensions: {
      width: 2.5,
      height: 8.3,
      thickness: 1.8
    },
    estimatedWeight: 3.8
  },
  viewMode: 'perspective',

  setUploadedImage: (image) => set({ uploadedImage: image }),
  setAnalysisResult: (result) => set((state) => ({
    analysisResult: result,
    parameters: {
      ...state.parameters,
      jewelryType: result.jewelry_type
    }
  })),
  setCurrentModel: (model) => set({ currentModel: model }),
  setCurrentProject: (projectId) => set({ currentProject: projectId }),
  setParameter: (key, value) => set((state) => ({
    parameters: { ...state.parameters, [key]: value }
  })),
  setViewMode: (mode) => set({ viewMode: mode }),

  loadGeneratedModels: async () => {
    try {
      const response = await fetch('http://localhost:8000/list-models');
      const data = await response.json();
      const models = data.models || [];

      // Cache de nombres en localStorage
      const cachedNames = JSON.parse(localStorage.getItem('modelNames') || '{}');

      // Generar nombres para modelos que no tengan
      const modelsWithNames = await Promise.all(
        models.map(async (model: GeneratedModel) => {
          if (model.name || cachedNames[model.id]) {
            return { ...model, name: model.name || cachedNames[model.id] };
          }

          // Intentar generar nombre con la thumbnail
          const thumbnailUrl = model.thumbnail_url || model.glb_url;
          if (thumbnailUrl && !thumbnailUrl.includes('localhost')) {
            try {
              const nameResponse = await fetch('http://localhost:8000/api/generate-model-name', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ image_url: thumbnailUrl }),
              });
              if (nameResponse.ok) {
                const { name } = await nameResponse.json();
                // Guardar en cache
                cachedNames[model.id] = name;
                localStorage.setItem('modelNames', JSON.stringify(cachedNames));
                return { ...model, name };
              }
            } catch (e) {
              console.error('Error generando nombre:', e);
            }
          }
          return { ...model, name: undefined };
        })
      );

      set({ generatedModels: modelsWithNames });
    } catch (error) {
      console.error('Error loading generated models:', error);
    }
  },

  loadModelById: (modelId: string) => {
    console.log('Store loadModelById called with:', modelId);

    const state = get();
    const generatedModel = state.generatedModels.find(m => m.id === modelId);

    if (!generatedModel) {
      console.error('Model not found in generatedModels:', modelId);
      return;
    }

    // Usar los datos reales del modelo generado
    const model = {
      id: modelId,
      url: `http://localhost:8000${generatedModel.glb_url}`, // URL completa para el visor 3D
      stats: {
        vertices: 0, // Will be updated when model loads in Viewport3D
        faces: 0,
        triangles: 0
      },
      ai_generated: true
    };

    console.log('Setting currentModel to:', model);
    console.log('Using glb_url:', generatedModel.glb_url);
    set({ currentModel: model });

    // Verificar que se actualizó correctamente
    const currentState = get();
    console.log('Current model after set:', currentState.currentModel);
  }
}));

export default useStore;