import React, { useEffect } from 'react';
import useStore from '../store/useStore';

interface ProjectManagerProps {
  onModelSelected?: (modelId: string) => void;
}

const ProjectManager: React.FC<ProjectManagerProps> = ({ onModelSelected }) => {
  const {
    generatedModels,
    currentModel,
    loadGeneratedModels,
    loadModelById
  } = useStore();

  // Cargar modelos al montar el componente
  useEffect(() => {
    loadGeneratedModels();
  }, [loadGeneratedModels]);

  // Función para formatear el tamaño del archivo
  const formatFileSize = (bytes: number): string => {
    const mb = bytes / (1024 * 1024);
    return `${mb.toFixed(1)} MB`;
  };

  // Función para formatear la fecha
  const formatDate = (dateString: string): string => {
    const date = new Date(dateString);
    return date.toLocaleDateString('es-ES', {
      day: '2-digit',
      month: '2-digit',
      year: '2-digit',
      hour: '2-digit',
      minute: '2-digit'
    });
  };

  // Función para generar un nombre de proyecto basado en el ID
  const generateProjectName = (id: string, index: number): string => {
    const letters = ['AN', 'PN', 'CL', 'BR', 'AR'];
    const types = ['SOL', 'DRP', 'HRT', 'GEM', 'LUX'];
    const letterCode = letters[index % letters.length];
    const typeCode = types[index % types.length];
    const number = String(index + 1).padStart(3, '0');
    return `${letterCode}-${typeCode}-${number}`;
  };

  const handleModelClick = (modelId: string) => {
    console.log('=== CLICK EN MODELO ===');
    console.log('Model ID:', modelId);
    loadModelById(modelId);
    console.log('loadModelById called for:', modelId);

    // Notificar a App.tsx para cambiar al step 5 (visor 3D)
    if (onModelSelected) {
      onModelSelected(modelId);
    }
  };

  return (
    <div className="panel">
      <h3 className="text-lg font-semibold mb-3">Modelos Generados</h3>
      <div className="space-y-2">
        {generatedModels.slice(0, 6).map((model, index) => (
          <button
            key={model.id}
            onClick={() => handleModelClick(model.id)}
            className={`w-full text-left p-2 rounded hover:bg-gray-50 transition-colors ${
              currentModel?.id === model.id ? 'bg-gold-50 border-l-4 border-gold-500' : ''
            }`}
          >
            <div className="flex justify-between items-start">
              <div className="flex-1">
                <p className="text-sm font-medium" style={{ fontWeight: 'bold', fontSize: '14px' }}>
                  {model.name || generateProjectName(model.id, index)}
                </p>
                <p className="text-xs text-gray-500">
                  {formatFileSize(model.file_size)} • {model.formats.length} formatos
                  {model.has_textures && ' • Con texturas'}
                </p>
              </div>
              <div className="text-right">
                <span className="text-xs text-gray-400">
                  {formatDate(model.created_at)}
                </span>
                <div className="flex gap-1 mt-1">
                  {model.formats.includes('glb') && (
                    <span className="text-xs bg-green-100 text-green-700 px-1 rounded">
                      GLB
                    </span>
                  )}
                  {model.has_textures && (
                    <span className="text-xs bg-blue-100 text-blue-700 px-1 rounded">
                      PBR
                    </span>
                  )}
                </div>
              </div>
            </div>
          </button>
        ))}
      </div>

      {generatedModels.length === 0 && (
        <div className="text-center py-4 text-gray-500">
          <p className="text-sm">No hay modelos generados</p>
          <p className="text-xs mt-1">Los modelos aparecerán aquí una vez generados</p>
        </div>
      )}

      <button
        className="w-full mt-3 px-3 py-2 text-sm text-white bg-gold-600 hover:bg-gold-700 rounded-lg font-medium transition-colors"
        onClick={() => loadGeneratedModels()}
      >
        🔄 Actualizar lista
      </button>
    </div>
  );
};

export default ProjectManager;