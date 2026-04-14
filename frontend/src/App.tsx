import React, { useState } from 'react';
import CloudImageUploader from './components/CloudImageUploader';
import TextTo3DFlow from './components/TextTo3DFlow';
import Viewport3D from './components/Viewport3D';
import ExportDialog from './components/ExportDialog';
import ProjectManager from './components/ProjectManager';
import useStore from './store/useStore';

function App() {
  const [showExportDialog, setShowExportDialog] = useState(false);
  const [currentStep, setCurrentStep] = useState(1); // Paso que se está VIENDO ahora
  const [highestStep, setHighestStep] = useState(1); // Paso más alto alcanzado
  const [flowMode, setFlowMode] = useState<'text' | 'image'>('text'); // Para el tab en paso 1
  const [resetKey, setResetKey] = useState(0); // Key to trigger reset in TextTo3DFlow
  const [analyzedImageData, setAnalyzedImageData] = useState<{ image_url: string, description: string, job_id: string } | null>(null);

  // Estados del flujo de creación — viven en App.tsx para sobrevivir al desmontaje de TextTo3DFlow
  const [userDescription, setUserDescription] = useState('');
  const [enhancedPrompt, setEnhancedPrompt] = useState('');
  const [singleImage, setSingleImage] = useState('');
  const [multiViewImages, setMultiViewImages] = useState<string[]>([]);
  const [flowQuality, setFlowQuality] = useState<'standard' | 'best'>('best');
  const [engine3D, setEngine3D] = useState<'meshy' | 'tripo' | 'hunyuan'>('meshy');

  // Estado del sidebar colapsable
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);

  const { currentModel, uploadedImage, setCurrentModel, loadGeneratedModels } = useStore();

  // Handler for when a model is generated from text/image flow
  const handleNewModel = (data: any) => {
    setCurrentModel({
      url: data.model_url,
      stats: {
        vertices: 0, // Will be updated when model loads
        faces: 0,
        triangles: 0
      },
      id: data.job_id,
    });
    setCurrentStep(5); // Go to 3D viewer step
    if (5 > highestStep) {
      setHighestStep(5);
    }

    // Auto-refresh de la lista de modelos con reintentos
    // (dar tiempo a que Meshy registre el modelo como SUCCEEDED)
    const refreshWithRetries = (attempt = 1, maxAttempts = 5) => {
      console.log(`Auto-refresh attempt ${attempt}/${maxAttempts}`);

      setTimeout(async () => {
        const modelsCountBefore = useStore.getState().generatedModels.length;
        await loadGeneratedModels();
        const modelsCountAfter = useStore.getState().generatedModels.length;

        console.log(`Models count: ${modelsCountBefore} → ${modelsCountAfter}`);

        // Si no apareció el nuevo modelo y aún hay intentos, reintentar
        if (modelsCountAfter === modelsCountBefore && attempt < maxAttempts) {
          refreshWithRetries(attempt + 1, maxAttempts);
        } else if (modelsCountAfter > modelsCountBefore) {
          console.log('✅ New model found in list!');
        }
      }, attempt === 1 ? 10000 : 15000); // 10s primer intento, 15s siguientes
    };

    refreshWithRetries();
  };

  // Handler to start a new jewelry creation
  const handleNewJewelry = () => {
    setCurrentStep(1);
    setHighestStep(1);
    setFlowMode('text');
    setCurrentModel(null);
    setAnalyzedImageData(null); // Clear analyzed image data
    // Reset lifted states
    setUserDescription('');
    setEnhancedPrompt('');
    setSingleImage('');
    setMultiViewImages([]);
    setFlowQuality('best');
    setEngine3D('meshy');
    setResetKey(prev => prev + 1); // Trigger reset in TextTo3DFlow
  };

  // Handler when user clicks on a previous model
  const handleModelSelected = (modelId: string) => {
    // This will be handled by ProjectManager calling useStore.loadModelById
    setCurrentStep(5); // Go directly to 3D viewer
    if (5 > highestStep) {
      setHighestStep(5);
    }
  };

  // Handler for TextTo3DFlow step changes
  const handleStepChange = (step: number) => {
    setCurrentStep(step);
    if (step > highestStep) {
      setHighestStep(step);
    }
  };

  // Handler for when image is analyzed with Claude Vision
  const handleImageAnalyzed = (data: { image_url: string, description: string, job_id: string }) => {
    // Store the analyzed image data to pass to TextTo3DFlow
    setAnalyzedImageData(data);
    // Switch to text flow mode so TextTo3DFlow takes control
    setFlowMode('text');
    // Jump directly to step 3 (Image) to show the uploaded image
    setCurrentStep(3);
    if (3 > highestStep) {
      setHighestStep(3);
    }
  };

  // Breadcrumb/Stepper component
  const Breadcrumb = () => {
    const steps = [
      { id: 1, name: 'Descripción', icon: '✏️' },
      { id: 2, name: 'Prompt IA', icon: '🤖' },
      { id: 3, name: 'Imagen', icon: '🎨' },
      { id: 4, name: 'Modelo 3D', icon: '🎯' },
      { id: 5, name: 'Visualizar', icon: '👁️' }
    ];

    const canGoToStep = (stepId: number) => {
      // Can go to any step that has been reached
      return stepId <= highestStep;
    };

    return (
      <div style={{
        padding: '16px 24px',
        borderBottom: '1px solid #e5e7eb',
        backgroundColor: 'white'
      }}>
        <div style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          maxWidth: '800px',
          margin: '0 auto',
          gap: '12px'
        }}>
          {steps.map((step, index) => (
            <React.Fragment key={step.id}>
              <div
                onClick={() => canGoToStep(step.id) ? setCurrentStep(step.id) : null}
                style={{
                  display: 'flex',
                  flexDirection: 'column',
                  alignItems: 'center',
                  gap: '4px',
                  cursor: canGoToStep(step.id) ? 'pointer' : 'default',
                  opacity: step.id > highestStep ? 0.4 : 1
                }}
              >
                <div style={{
                  width: '32px',
                  height: '32px',
                  borderRadius: '50%',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  fontSize: '14px',
                  fontWeight: 'bold',
                  backgroundColor: step.id === currentStep ? '#f59e0b' :
                                  step.id < highestStep ? '#059669' : '#e5e7eb',
                  color: step.id <= highestStep ? 'white' : '#6b7280',
                  transition: 'all 0.2s'
                }}>
                  {step.id < highestStep && step.id !== currentStep ? '✓' : step.icon}
                </div>
                <span style={{
                  fontSize: '11px',
                  fontWeight: step.id === currentStep ? 'bold' : 'normal',
                  color: step.id === currentStep ? '#f59e0b' :
                         step.id < highestStep ? '#059669' : '#6b7280'
                }}>
                  {step.name}
                </span>
              </div>

              {index < steps.length - 1 && (
                <div style={{
                  width: '40px',
                  height: '2px',
                  backgroundColor: step.id < highestStep ? '#059669' : '#e5e7eb',
                  marginTop: '-12px'
                }} />
              )}
            </React.Fragment>
          ))}
        </div>
      </div>
    );
  };

  // Central content based on current step
  const CentralContent = () => {
    switch (currentStep) {
      case 1:
        return (
          <div style={{ padding: '32px', maxWidth: '600px', margin: '0 auto' }}>
            {/* Tabs for text/image mode */}
            <div style={{ display: 'flex', marginBottom: '24px', borderBottom: '1px solid #e5e7eb' }}>
              <button
                onClick={() => setFlowMode('text')}
                style={{
                  flex: 1, padding: '12px 24px', fontWeight: 'bold', fontSize: '14px',
                  borderBottom: flowMode === 'text' ? '3px solid #f59e0b' : '3px solid transparent',
                  backgroundColor: 'transparent', border: 'none', cursor: 'pointer',
                  color: flowMode === 'text' ? '#f59e0b' : '#6b7280',
                }}
              >
                ✏️ Describir Joya
              </button>
              <button
                onClick={() => setFlowMode('image')}
                style={{
                  flex: 1, padding: '12px 24px', fontWeight: 'bold', fontSize: '14px',
                  borderBottom: flowMode === 'image' ? '3px solid #f59e0b' : '3px solid transparent',
                  backgroundColor: 'transparent', border: 'none', cursor: 'pointer',
                  color: flowMode === 'image' ? '#f59e0b' : '#6b7280',
                }}
              >
                📷 Subir Imagen
              </button>
            </div>

            {flowMode === 'image' && <CloudImageUploader onImageAnalyzed={handleImageAnalyzed} />}
          </div>
        );

      case 2:
      case 3:
      case 4:
        return null; // TextTo3DFlow will be rendered outside the switch

      case 5:
        return (
          <div style={{ height: '100%', position: 'relative' }}>
            <Viewport3D />
            {!currentModel && (
              <div style={{
                position: 'absolute',
                top: '50%',
                left: '50%',
                transform: 'translate(-50%, -50%)',
                textAlign: 'center'
              }}>
                <div style={{ fontSize: '48px', marginBottom: '16px' }}>🎯</div>
                <h3 style={{ fontSize: '18px', fontWeight: 'bold', marginBottom: '8px' }}>
                  Modelo 3D
                </h3>
                <p style={{ color: '#666', fontSize: '14px' }}>
                  El modelo 3D aparecerá aquí una vez generado
                </p>
                <button
                  onClick={handleNewJewelry}
                  style={{
                    marginTop: '16px',
                    padding: '12px 24px',
                    backgroundColor: '#f59e0b',
                    color: 'white',
                    border: 'none',
                    borderRadius: '8px',
                    fontSize: '14px',
                    fontWeight: 'bold',
                    cursor: 'pointer',
                  }}
                >
                  🔄 Crear otra joya
                </button>
              </div>
            )}
            {currentModel && (
              <div style={{
                position: 'absolute',
                bottom: '20px',
                left: '50%',
                transform: 'translateX(-50%)',
                backgroundColor: 'white',
                padding: '12px 24px',
                borderRadius: '8px',
                boxShadow: '0 4px 12px rgba(0,0,0,0.1)',
                border: '1px solid #e5e7eb'
              }}>
                <button
                  onClick={handleNewJewelry}
                  style={{
                    padding: '8px 16px',
                    backgroundColor: '#f59e0b',
                    color: 'white',
                    border: 'none',
                    borderRadius: '6px',
                    fontSize: '13px',
                    fontWeight: 'bold',
                    cursor: 'pointer',
                  }}
                >
                  🔄 Crear otra joya
                </button>
              </div>
            )}
          </div>
        );

      default:
        return null;
    }
  };

  return (
    <div className="flex flex-col h-screen bg-gray-50">
      <header className="bg-white shadow-sm border-b border-gray-200">
        <div className="px-4 py-3 flex items-center justify-between">
          <div className="flex items-center gap-4">
            <h1 className="text-2xl font-bold text-gold-600">GabiMore</h1>
            <span className="text-sm text-gray-500">Sistema de Diseño de Joyería 3D</span>
          </div>
          <div className="flex gap-2">
            <button
              className="btn-primary"
              onClick={() => setShowExportDialog(true)}
              disabled={!currentModel}
            >
              Exportar 3D
            </button>
            <button
              className="btn-secondary"
              disabled={!currentModel}
            >
              Generar Ficha
            </button>
          </div>
        </div>
      </header>

      <div className="flex flex-1 overflow-hidden">
        {/* Sidebar colapsable */}
        <div style={{
          width: sidebarCollapsed ? '48px' : '260px',
          minWidth: sidebarCollapsed ? '48px' : '260px',
          transition: 'width 200ms ease, min-width 200ms ease',
          borderRight: '1px solid #e5e7eb',
          backgroundColor: '#f9fafb',
          display: 'flex',
          flexDirection: 'column',
          overflow: 'hidden',
          height: '100%',
        }}>
          {/* Header del sidebar */}
          <div style={{
            padding: sidebarCollapsed ? '12px 8px' : '12px 16px',
            display: 'flex',
            alignItems: 'center',
            justifyContent: sidebarCollapsed ? 'center' : 'space-between',
            gap: '8px',
          }}>
            {!sidebarCollapsed && (
              <button
                onClick={handleNewJewelry}
                style={{
                  flex: 1,
                  padding: '10px 16px',
                  backgroundColor: '#f59e0b',
                  color: 'white',
                  border: 'none',
                  borderRadius: '8px',
                  fontSize: '14px',
                  fontWeight: '600',
                  cursor: 'pointer',
                  whiteSpace: 'nowrap',
                }}
              >
                + Nueva Joya
              </button>
            )}
            <button
              onClick={() => setSidebarCollapsed(!sidebarCollapsed)}
              style={{
                padding: '8px',
                backgroundColor: 'transparent',
                border: 'none',
                cursor: 'pointer',
                fontSize: '18px',
                color: '#6b7280',
                borderRadius: '6px',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                flexShrink: 0,
              }}
              title={sidebarCollapsed ? 'Abrir sidebar' : 'Cerrar sidebar'}
            >
              {sidebarCollapsed ? '☰' : '◀'}
            </button>
          </div>

          {/* Lista de modelos — solo si está abierto */}
          {!sidebarCollapsed && (
            <div style={{ flex: 1, overflowY: 'auto', padding: '0 8px 12px 8px' }}>
              <ProjectManager onModelSelected={handleModelSelected} />
            </div>
          )}

          {/* Cuando está colapsado, mostrar botón Nueva Joya como icono */}
          {sidebarCollapsed && (
            <div style={{ padding: '8px', display: 'flex', justifyContent: 'center' }}>
              <button
                onClick={handleNewJewelry}
                style={{
                  width: '32px',
                  height: '32px',
                  backgroundColor: '#f59e0b',
                  color: 'white',
                  border: 'none',
                  borderRadius: '8px',
                  fontSize: '18px',
                  cursor: 'pointer',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                }}
                title="Nueva Joya"
              >
                +
              </button>
            </div>
          )}
        </div>

        {/* Área central */}
        <div className="flex-1 flex flex-col">
          <Breadcrumb />
          <div className="flex-1 overflow-auto">
            <CentralContent />

            {/* TextTo3DFlow never unmounts to maintain state across steps */}
            <div style={{ display: (currentStep >= 1 && currentStep <= 4 && flowMode === 'text') ? 'block' : 'none' }}>
              <TextTo3DFlow
                onModelGenerated={handleNewModel}
                onStepChange={handleStepChange}
                currentStep={currentStep}
                resetKey={resetKey}
                initialImage={analyzedImageData?.image_url}
                initialPrompt={analyzedImageData?.description}
                initialStep={analyzedImageData ? 3 : undefined}
                userDescription={userDescription}
                setUserDescription={setUserDescription}
                enhancedPrompt={enhancedPrompt}
                setEnhancedPrompt={setEnhancedPrompt}
                singleImage={singleImage}
                setSingleImage={setSingleImage}
                multiViewImages={multiViewImages}
                setMultiViewImages={setMultiViewImages}
                flowQuality={flowQuality}
                setFlowQuality={setFlowQuality}
                engine3D={engine3D}
                setEngine3D={setEngine3D}
              />
            </div>
          </div>
        </div>
      </div>

      {/* Footer con stats */}
      <div className="bg-white border-t border-gray-200 px-4 py-2">
        <div className="flex justify-between items-center text-sm text-gray-600">
          <span>Estado: {currentModel ? 'Modelo generado' : 'Listo'}</span>
          {currentModel && (
            <>
              <span>Vértices: {currentModel.vertices || 0}</span>
              <span>Caras: {currentModel.faces || 0}</span>
            </>
          )}
        </div>
      </div>

      {showExportDialog && (
        <ExportDialog onClose={() => setShowExportDialog(false)} />
      )}
    </div>
  );
}

export default App;