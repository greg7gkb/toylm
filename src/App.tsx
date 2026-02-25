import React, { useState, useCallback } from 'react';
import { Header } from './ui/components/layout/Header';
import { ModeSelector } from './ui/components/layout/ModeSelector';
import { TrainingPanel } from './ui/components/training/TrainingPanel';
import { InferencePanel } from './ui/components/inference/InferencePanel';
import { SerializedModel } from './core/types';

export function App() {
  const [mode, setMode] = useState<'training' | 'inference'>('training');
  const [serializedModel, setSerializedModel] = useState<SerializedModel | null>(null);

  const handleModelReady = useCallback((model: SerializedModel) => {
    setSerializedModel(model);
  }, []);

  return (
    <div className="app">
      <Header />
      <ModeSelector
        mode={mode}
        onModeChange={setMode}
        modelTrained={serializedModel !== null}
      />
      {mode === 'training' ? (
        <TrainingPanel onModelReady={handleModelReady} />
      ) : (
        <InferencePanel serializedModel={serializedModel} />
      )}
    </div>
  );
}
