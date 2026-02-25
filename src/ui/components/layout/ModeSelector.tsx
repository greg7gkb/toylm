interface Props {
  mode: 'training' | 'inference';
  onModeChange: (mode: 'training' | 'inference') => void;
  modelTrained: boolean;
}

export function ModeSelector({ mode, onModeChange, modelTrained }: Props) {
  return (
    <div className="mode-selector">
      <button
        className={`tab${mode === 'training' ? ' active' : ''}`}
        onClick={() => onModeChange('training')}
      >
        Training
      </button>
      <button
        className={`tab${mode === 'inference' ? ' active' : ''}`}
        onClick={() => onModeChange('inference')}
        disabled={!modelTrained}
      >
        Inference
        {!modelTrained && (
          <span className="tab-tooltip">Train a model first</span>
        )}
      </button>
    </div>
  );
}
