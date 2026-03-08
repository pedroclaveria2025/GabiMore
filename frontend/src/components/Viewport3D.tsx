import React from 'react';
import useStore from '../store/useStore';

// Declare model-viewer as a valid JSX element
declare global {
    namespace JSX {
        interface IntrinsicElements {
            'model-viewer': any;
        }
    }
}

// Simple model viewer component using Google's model-viewer
const ModelViewer = React.memo(({ modelUrl, thumbnailUrl }: { modelUrl?: string; thumbnailUrl?: string }) => {
    // TODOS los hooks PRIMERO, ANTES de cualquier return condicional
    const modelViewerRef = React.useRef<any>(null);
    const [loading, setLoading] = React.useState(false);
    const [error, setError] = React.useState<string | null>(null);
    const [isModelReady, setIsModelReady] = React.useState(false);

    // useEffect TAMBIÉN debe estar ANTES de cualquier return condicional
    React.useEffect(() => {
        if (modelUrl) {
            console.log('🔄 useEffect ejecutándose con modelUrl:', modelUrl);
            setLoading(true);
            setError(null);

            // Timeout de seguridad - si después de 5 segundos no se ha cargado, quitar el spinner
            const safetyTimeout = setTimeout(() => {
                console.log('⏱️ Timeout de seguridad activado - removiendo spinner de carga');
                setLoading(false);
            }, 5000);

            // Esperar un momento para que el ref esté disponible
            const setupTimeout = setTimeout(() => {
                if (modelViewerRef.current) {
                    console.log('📦 model-viewer ref encontrado, añadiendo listeners');
                    const viewer = modelViewerRef.current;

                    const handleLoad = () => {
                        console.log('✅ Model loaded successfully via load event');
                        clearTimeout(safetyTimeout);
                        setLoading(false);
                        setIsModelReady(true);

                        // Debug visibility after load
                        const rect = viewer.getBoundingClientRect();
                        console.log('🎯 After load - dimensions:', {
                            width: rect.width,
                            height: rect.height,
                            visible: rect.width > 0 && rect.height > 0
                        });

                        // Force camera to frame the model
                        if (viewer.getCameraOrbit) {
                            const orbit = viewer.getCameraOrbit();
                            console.log('📷 Current camera orbit:', orbit);
                        }

                        // Reset camera to frame the model
                        if (viewer.resetTurntableRotation) {
                            viewer.resetTurntableRotation();
                        }

                        // Update framing
                        if (viewer.updateFraming) {
                            viewer.updateFraming();
                        }
                    };

                    const handleError = (e: any) => {
                        console.error('❌ Error loading model:', e);
                        clearTimeout(safetyTimeout);
                        setLoading(false);
                        setError('Error al cargar el modelo 3D');
                    };

                    const handleModelVisibility = (e: any) => {
                        console.log('👁️ Model visibility changed:', e.detail);
                        if (e.detail.visible) {
                            clearTimeout(safetyTimeout);
                            setLoading(false);
                            setIsModelReady(true);
                        }
                    };

                    const handleProgress = (e: any) => {
                        console.log('📊 Loading progress:', e.detail);
                    };

                    // Limpiar listeners previos si existen
                    viewer.removeEventListener('load', handleLoad);
                    viewer.removeEventListener('error', handleError);
                    viewer.removeEventListener('model-visibility', handleModelVisibility);
                    viewer.removeEventListener('progress', handleProgress);

                    // Agregar nuevos listeners
                    viewer.addEventListener('load', handleLoad);
                    viewer.addEventListener('error', handleError);
                    viewer.addEventListener('model-visibility', handleModelVisibility);
                    viewer.addEventListener('progress', handleProgress);

                    // Log state of viewer
                    console.log('📋 Viewer state:', {
                        src: viewer.src,
                        loaded: viewer.loaded,
                        modelIsVisible: viewer.modelIsVisible,
                        canActivateAR: viewer.canActivateAR
                    });

                    // Verificar si ya está cargado
                    if (viewer.loaded || viewer.modelIsVisible) {
                        console.log('✅ Model already loaded (viewer.loaded =', viewer.loaded, ', modelIsVisible =', viewer.modelIsVisible, ')');
                        clearTimeout(safetyTimeout);
                        setLoading(false);
                        setIsModelReady(true);

                        // Debug: Check element dimensions and visibility
                        const rect = viewer.getBoundingClientRect();
                        console.log('🎯 Model-viewer dimensions:', {
                            width: rect.width,
                            height: rect.height,
                            top: rect.top,
                            left: rect.left,
                            visible: rect.width > 0 && rect.height > 0
                        });

                        // Check computed styles
                        const styles = window.getComputedStyle(viewer);
                        console.log('🎨 Model-viewer computed styles:', {
                            display: styles.display,
                            visibility: styles.visibility,
                            opacity: styles.opacity,
                            zIndex: styles.zIndex
                        });
                    }

                    // Forzar actualización del src si es necesario
                    if (viewer.src !== modelUrl) {
                        console.log('🔄 Actualizando src del model-viewer de', viewer.src, 'a', modelUrl);
                        viewer.src = modelUrl;

                        // También intentar llamar a updateComplete después de cambiar el src
                        viewer.updateComplete.then(() => {
                            console.log('📦 model-viewer updateComplete después de cambiar src');
                            if (viewer.loaded || viewer.modelIsVisible) {
                                clearTimeout(safetyTimeout);
                                setLoading(false);
                                setIsModelReady(true);
                            }
                        }).catch((e: any) => {
                            console.error('❌ Error en updateComplete:', e);
                        });
                    }
                } else {
                    console.log('⚠️ model-viewer ref no disponible');
                    clearTimeout(safetyTimeout);
                    setLoading(false);
                }
            }, 100);

            // Cleanup function
            return () => {
                clearTimeout(safetyTimeout);
                clearTimeout(setupTimeout);
                if (modelViewerRef.current) {
                    const viewer = modelViewerRef.current;
                    viewer.removeEventListener('load', () => {});
                    viewer.removeEventListener('error', () => {});
                    viewer.removeEventListener('model-visibility', () => {});
                    viewer.removeEventListener('progress', () => {});
                }
            };
        }
    }, [modelUrl]);

    // Debug del componente ModelViewer (solo en cambio de URL)
    React.useEffect(() => {
        if (modelUrl) {
            console.log('🔍 ModelViewer - modelUrl cambiado a:', modelUrl);
        }
    }, [modelUrl]);

    // AHORA sí podemos hacer returns condicionales
    if (!modelUrl) {
        console.log('⚠️ No modelUrl provided, showing placeholder');
        return (
            <div style={{
                width: '100%',
                height: '100%',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                background: '#f0f0f0',
                minHeight: '500px'
            }}>
                <p style={{ color: '#666', fontSize: '18px' }}>
                    Sube una imagen para generar el modelo 3D
                </p>
            </div>
        );
    }

    return (
        <div style={{ position: 'relative', width: '100%', height: '100%', minHeight: '500px' }}>
            {loading && (
                <div style={{
                    position: 'absolute',
                    top: 0,
                    left: 0,
                    right: 0,
                    bottom: 0,
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    background: 'rgba(240, 240, 240, 0.9)',
                    zIndex: 10,
                    pointerEvents: 'none'  // Permite que los eventos de mouse pasen a través
                }}>
                    <div style={{ textAlign: 'center' }}>
                        <div style={{ fontSize: '24px', marginBottom: '10px' }}>🔄</div>
                        <p style={{ color: '#666', fontSize: '14px' }}>Cargando modelo 3D...</p>
                        <p style={{ color: '#888', fontSize: '12px' }}>URL: {modelUrl?.substring(0, 60)}...</p>
                    </div>
                </div>
            )}

            {error && (
                <div style={{
                    position: 'absolute',
                    top: 20,
                    left: 20,
                    right: 20,
                    background: '#ffebee',
                    color: '#c62828',
                    padding: '10px',
                    borderRadius: '4px',
                    zIndex: 15
                }}>
                    {error}
                </div>
            )}

            <model-viewer
                ref={modelViewerRef}
                src={modelUrl}
                alt="Modelo 3D"
                camera-controls
                auto-rotate
                shadow-intensity="1"
                camera-orbit="0deg 75deg 105%"
                field-of-view="30deg"
                min-camera-orbit="auto auto 50%"
                max-camera-orbit="auto auto 200%"
                exposure="1"
                environment-image="neutral"
                skybox-image=""
                style={{
                    width: '100%',
                    height: '500px',
                    backgroundColor: '#f0f0f0',
                    display: 'block',
                    '--poster-color': 'transparent'
                }}
                loading="eager"
                reveal="auto"
                tone-mapping="neutral"
                shadow-softness="0.5"
            ></model-viewer>
        </div>
    );
});

ModelViewer.displayName = 'ModelViewer';

const Viewport3D: React.FC = () => {
    const { currentModel } = useStore();

    // Get model URL if we have a completed cloud-generated model - usar URL completa
    let modelUrl = currentModel?.id
        ? `http://localhost:8000/api/download/${currentModel.id}/model.glb`
        : undefined;
    const thumbnailUrl = currentModel?.thumbnail_url || '';

    // Debug logging solo en cambios
    React.useEffect(() => {
        console.log('=== Viewport3D Model Changed ===');
        console.log('currentModel:', currentModel);
        console.log('modelUrl:', modelUrl);
        console.log('========================');
    }, [currentModel?.id]);

    return (
        <div className="w-full h-full bg-gradient-to-br from-gray-50 to-gray-100">
            <ModelViewer
                modelUrl={modelUrl}
                thumbnailUrl={thumbnailUrl}
            />

            <div className="absolute top-4 left-4 flex gap-2">
                <button className="px-3 py-1 bg-white rounded shadow-md text-sm hover:bg-gray-50">
                    Top
                </button>
                <button className="px-3 py-1 bg-white rounded shadow-md text-sm hover:bg-gray-50">
                    Front
                </button>
                <button className="px-3 py-1 bg-white rounded shadow-md text-sm hover:bg-gray-50">
                    Right
                </button>
                <button className="px-3 py-1 bg-white rounded shadow-md text-sm hover:bg-gray-50">
                    Persp
                </button>
            </div>
        </div>
    );
};

export default Viewport3D;