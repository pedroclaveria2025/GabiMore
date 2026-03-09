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
    <div>
      <div>
        {generatedModels.map((model, index) => (
          <div
            key={model.id}
            onClick={() => handleModelClick(model.id)}
            style={{
              padding: '10px 12px',
              borderRadius: '8px',
              cursor: 'pointer',
              fontSize: '14px',
              color: '#374151',
              backgroundColor: currentModel?.id === model.id ? '#fef3c7' : 'transparent',
              overflow: 'hidden',
              textOverflow: 'ellipsis',
              whiteSpace: 'nowrap',
              transition: 'background-color 150ms ease',
            }}
            onMouseEnter={(e) => {
              if (currentModel?.id !== model.id) e.currentTarget.style.backgroundColor = '#f3f4f6';
            }}
            onMouseLeave={(e) => {
              if (currentModel?.id !== model.id) e.currentTarget.style.backgroundColor = 'transparent';
            }}
            title={model.name || generateProjectName(model.id, index)}
          >
            {model.name || generateProjectName(model.id, index)}
          </div>
        ))}
      </div>

      {generatedModels.length === 0 && (
        <div style={{ textAlign: 'center', padding: '20px', color: '#9ca3af', fontSize: '14px' }}>
          Sin modelos aún
        </div>
      )}
    </div>
  );
};

export default ProjectManager;