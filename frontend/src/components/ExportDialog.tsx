import React, { useState } from 'react';
import api from '../services/api';
import useStore from '../store/useStore';

interface ExportDialogProps {
  onClose: () => void;
}

const ExportDialog: React.FC<ExportDialogProps> = ({ onClose }) => {
  const { currentModel } = useStore();
  const [selectedFormat, setSelectedFormat] = useState('obj');
  const [includeStones, setIncludeStones] = useState(true);
  const [separateComponents, setSeparateComponents] = useState(false);
  const [isExporting, setIsExporting] = useState(false);

  const formats = [
    { id: 'obj', name: 'OBJ', description: 'Universal, compatible con todos los programas 3D' },
    { id: 'stl', name: 'STL', description: 'Para impresión 3D y fundición' },
    { id: 'step', name: 'STEP', description: 'Para Rhino y MatrixGold (CAD)' },
    { id: '3dm', name: '3DM', description: 'Formato nativo de Rhino' },
    { id: 'fbx', name: 'FBX', description: 'Para Maya y Cinema 4D' },
    { id: 'gltf', name: 'glTF', description: 'Para visualización web' },
  ];

  const handleExport = async () => {
    if (!currentModel) return;

    setIsExporting(true);
    try {
      await api.exportModel({
        model_id: currentModel.id,
        format: selectedFormat,
        include_stones: includeStones,
        separate_components: separateComponents,
      });
      onClose();
    } catch (error) {
      console.error('Error exporting:', error);
    } finally {
      setIsExporting(false);
    }
  };

  return (
    <div className="fixed inset-0 bg-black bg-opacity-50 flex items-center justify-center z-50">
      <div className="bg-white rounded-lg p-6 w-full max-w-md">
        <h2 className="text-xl font-bold mb-4">Exportar Modelo 3D</h2>

        <div className="space-y-4">
          <div>
            <label className="block text-sm font-medium text-gray-700 mb-2">
              Formato de exportación
            </label>
            <div className="space-y-2">
              {formats.map((format) => (
                <label
                  key={format.id}
                  className={`block p-3 rounded-lg border-2 cursor-pointer transition-all ${
                    selectedFormat === format.id
                      ? 'border-gold-500 bg-gold-50'
                      : 'border-gray-200 hover:border-gold-300'
                  }`}
                >
                  <input
                    type="radio"
                    name="format"
                    value={format.id}
                    checked={selectedFormat === format.id}
                    onChange={(e) => setSelectedFormat(e.target.value)}
                    className="sr-only"
                  />
                  <div>
                    <span className="font-medium">.{format.name}</span>
                    <p className="text-xs text-gray-600 mt-1">{format.description}</p>
                  </div>
                </label>
              ))}
            </div>
          </div>

          <div className="space-y-3">
            <label className="flex items-center">
              <input
                type="checkbox"
                checked={includeStones}
                onChange={(e) => setIncludeStones(e.target.checked)}
                className="mr-2"
              />
              <span className="text-sm">Incluir piedras en el modelo</span>
            </label>

            <label className="flex items-center">
              <input
                type="checkbox"
                checked={separateComponents}
                onChange={(e) => setSeparateComponents(e.target.checked)}
                className="mr-2"
              />
              <span className="text-sm">Exportar componentes por separado</span>
            </label>
          </div>
        </div>

        <div className="flex gap-3 mt-6">
          <button
            onClick={onClose}
            className="flex-1 px-4 py-2 border border-gray-300 rounded-lg hover:bg-gray-50"
            disabled={isExporting}
          >
            Cancelar
          </button>
          <button
            onClick={handleExport}
            className="flex-1 btn-primary"
            disabled={isExporting}
          >
            {isExporting ? 'Exportando...' : 'Exportar'}
          </button>
        </div>
      </div>
    </div>
  );
};

export default ExportDialog;