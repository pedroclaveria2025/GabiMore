// CloudImageUploader.tsx - Analyze jewelry image with Claude Vision
import React, { useState } from 'react';
import { useDropzone } from 'react-dropzone';

interface CloudImageUploaderProps {
  onImageAnalyzed: (data: { image_url: string, description: string, job_id: string }) => void;
}

const CloudImageUploader: React.FC<CloudImageUploaderProps> = ({ onImageAnalyzed }) => {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [imagePreview, setImagePreview] = useState<string>('');
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const onDrop = (acceptedFiles: File[]) => {
    if (acceptedFiles.length > 0) {
      const file = acceptedFiles[0];
      setSelectedFile(file);

      // Create preview
      const preview = URL.createObjectURL(file);
      setImagePreview(preview);
      setError(null);
    }
  };

  const removeImage = () => {
    setSelectedFile(null);
    setImagePreview('');
    if (imagePreview) {
      URL.revokeObjectURL(imagePreview);
    }
  };

  const analyzeImage = async () => {
    if (!selectedFile) {
      setError('Por favor selecciona una imagen');
      return;
    }

    setError(null);
    setIsAnalyzing(true);

    try {
      const formData = new FormData();
      formData.append('file', selectedFile);

      const response = await fetch('http://localhost:8000/api/describe-image', {
        method: 'POST',
        body: formData
      });

      if (!response.ok) {
        const errorData = await response.json();
        throw new Error(errorData.error || 'Error al analizar la imagen');
      }

      const data = await response.json();

      // Call callback with the analyzed image data
      onImageAnalyzed({
        image_url: data.image_url,
        description: data.description,
        job_id: data.job_id
      });

      // Reset component state after successful analysis
      removeImage();

    } catch (error: any) {
      console.error('Error analyzing image:', error);
      setError(error.message || 'Error al analizar la imagen');
    } finally {
      setIsAnalyzing(false);
    }
  };

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: {
      'image/*': ['.png', '.jpg', '.jpeg']
    },
    maxFiles: 1,
    disabled: isAnalyzing
  });

  return (
    <div style={{ maxWidth: '600px', margin: '0 auto', padding: '32px' }}>
      <h3 style={{ fontSize: '18px', fontWeight: 'bold', marginBottom: '16px', textAlign: 'center' }}>
        📷 Subir Imagen de Joya
      </h3>

      <p style={{ fontSize: '14px', color: '#666', marginBottom: '24px', textAlign: 'center' }}>
        Sube una foto de la joya que quieres recrear. La IA analizará la imagen y generará una descripción técnica.
      </p>

      {/* Drop Zone */}
      <div
        {...getRootProps()}
        style={{
          border: '2px dashed #e5e7eb',
          borderRadius: '12px',
          padding: '48px 24px',
          textAlign: 'center',
          backgroundColor: isDragActive ? '#f0f9ff' : '#fafafa',
          borderColor: isDragActive ? '#0ea5e9' : '#e5e7eb',
          cursor: isAnalyzing ? 'not-allowed' : 'pointer',
          transition: 'all 0.2s',
          opacity: isAnalyzing ? 0.6 : 1,
        }}
      >
        <input {...getInputProps()} />

        {imagePreview ? (
          <div>
            <img
              src={imagePreview}
              alt="Preview"
              style={{
                width: '100%',
                maxWidth: '300px',
                height: 'auto',
                borderRadius: '8px',
                marginBottom: '16px',
                boxShadow: '0 4px 12px rgba(0,0,0,0.1)'
              }}
            />
            <div style={{ display: 'flex', gap: '12px', justifyContent: 'center' }}>
              <button
                onClick={(e) => {
                  e.stopPropagation();
                  removeImage();
                }}
                disabled={isAnalyzing}
                style={{
                  padding: '8px 16px',
                  backgroundColor: 'white',
                  color: '#6b7280',
                  border: '1px solid #e5e7eb',
                  borderRadius: '6px',
                  fontSize: '13px',
                  cursor: isAnalyzing ? 'not-allowed' : 'pointer'
                }}
              >
                🗑️ Quitar
              </button>
              <button
                onClick={(e) => {
                  e.stopPropagation();
                  analyzeImage();
                }}
                disabled={isAnalyzing}
                style={{
                  padding: '8px 16px',
                  backgroundColor: isAnalyzing ? '#9ca3af' : '#f59e0b',
                  color: 'white',
                  border: 'none',
                  borderRadius: '6px',
                  fontSize: '13px',
                  fontWeight: 'bold',
                  cursor: isAnalyzing ? 'not-allowed' : 'pointer'
                }}
              >
                {isAnalyzing ? '🔍 Analizando...' : '🔍 Analizar Joya'}
              </button>
            </div>
          </div>
        ) : (
          <div>
            <div style={{ fontSize: '48px', marginBottom: '16px' }}>📸</div>
            <p style={{ fontSize: '16px', fontWeight: '600', marginBottom: '8px' }}>
              {isDragActive ? '📂 Suelta la imagen aquí' : '📂 Arrastra una imagen o haz clic'}
            </p>
            <p style={{ fontSize: '13px', color: '#666' }}>
              Formatos soportados: JPG, PNG (máximo 10MB)
            </p>
          </div>
        )}
      </div>

      {/* Error Message */}
      {error && (
        <div style={{
          marginTop: '16px',
          padding: '12px',
          backgroundColor: '#fef2f2',
          border: '1px solid #fecaca',
          borderRadius: '8px',
          color: '#dc2626',
          fontSize: '14px',
          textAlign: 'center'
        }}>
          ❌ {error}
        </div>
      )}

      {/* Instructions */}
      <div style={{
        marginTop: '24px',
        padding: '16px',
        backgroundColor: '#f0f9ff',
        border: '1px solid #bae6fd',
        borderRadius: '8px',
        fontSize: '13px',
        color: '#0369a1'
      }}>
        <h4 style={{ fontSize: '14px', fontWeight: 'bold', marginBottom: '8px' }}>
          💡 Tips para mejores resultados:
        </h4>
        <ul style={{ paddingLeft: '16px', margin: 0 }}>
          <li>Usa fotos con buena iluminación y fondo neutro</li>
          <li>La joya debe ser el objeto principal de la imagen</li>
          <li>Evita reflejos excesivos o sombras muy marcadas</li>
          <li>Fotos frontales o en ángulo de 3/4 funcionan mejor</li>
        </ul>
      </div>
    </div>
  );
};

export default CloudImageUploader;