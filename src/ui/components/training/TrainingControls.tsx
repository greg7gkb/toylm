import React from 'react';

interface Props {
  status: 'idle' | 'ready' | 'training' | 'paused' | 'done';
  onInit: () => void;
  onStart: () => void;
  onPause: () => void;
  onReset: () => void;
  onExport: () => void;
  learningRate: number;
  onLearningRateChange: (lr: number) => void;
  currentStep: number;
  currentLoss: number | null;
}

// Map a log-scale slider (0..1) to learning rate range [0.0001, 0.01]
const LR_MIN = 0.0001;
const LR_MAX = 0.01;
const LOG_MIN = Math.log10(LR_MIN);
const LOG_MAX = Math.log10(LR_MAX);

function lrToSlider(lr: number): number {
  const log = Math.log10(Math.max(LR_MIN, Math.min(LR_MAX, lr)));
  return (log - LOG_MIN) / (LOG_MAX - LOG_MIN);
}

function sliderToLr(val: number): number {
  const log = LOG_MIN + val * (LOG_MAX - LOG_MIN);
  return Math.pow(10, log);
}

export function TrainingControls({
  status,
  onInit,
  onStart,
  onPause,
  onReset,
  onExport,
  learningRate,
  onLearningRateChange,
  currentStep,
  currentLoss,
}: Props) {
  const isIdle = status === 'idle';
  const isReady = status === 'ready';
  const isTraining = status === 'training';
  const isPaused = status === 'paused';
  const isDone = status === 'done';
  const canStart = isReady || isPaused;
  const canReset = !isIdle;

  return (
    <div className="card">
      <div className="card-title">Training Controls</div>

      {/* Action Buttons */}
      <div className="flex flex-wrap gap-sm" style={{ marginTop: '0.75rem' }}>
        {isIdle && (
          <button className="btn btn-primary" onClick={onInit}>
            Initialize
          </button>
        )}
        {canStart && (
          <button className="btn btn-primary" onClick={onStart}>
            {isPaused ? 'Resume' : 'Start Training'}
          </button>
        )}
        {isTraining && (
          <button className="btn" onClick={onPause}>
            Pause
          </button>
        )}
        {canReset && (
          <button className="btn btn-danger" onClick={onReset}>
            Reset
          </button>
        )}
        {(isPaused || isDone) && (
          <button className="btn" onClick={onExport}>
            Export Model
          </button>
        )}
      </div>

      {/* Learning Rate Slider */}
      <div className="control-group" style={{ marginTop: '1rem' }}>
        <label>
          Learning Rate: {learningRate.toExponential(2)}
        </label>
        <input
          className="slider"
          type="range"
          min={0}
          max={1}
          step={0.01}
          value={lrToSlider(learningRate)}
          onChange={(e) => onLearningRateChange(sliderToLr(parseFloat(e.target.value)))}
          disabled={isIdle}
          style={{ width: '100%' }}
        />
        <div className="flex justify-between text-xs text-muted" style={{ marginTop: '0.15rem' }}>
          <span>{LR_MIN}</span>
          <span>{LR_MAX}</span>
        </div>
      </div>

      {/* Current Stats */}
      <div
        className="flex gap-md"
        style={{
          marginTop: '0.75rem',
          padding: '0.5rem 0.75rem',
          background: 'var(--bg-secondary)',
          borderRadius: 'var(--border-radius-sm)',
        }}
      >
        <div className="control-group">
          <label>Step</label>
          <span className="text-mono" style={{ fontSize: '0.95rem' }}>
            {currentStep}
          </span>
        </div>
        <div className="control-group">
          <label>Loss</label>
          <span className="text-mono" style={{ fontSize: '0.95rem' }}>
            {currentLoss !== null ? currentLoss.toFixed(4) : '--'}
          </span>
        </div>
        <div className="control-group">
          <label>Status</label>
          <span
            className="text-mono"
            style={{
              fontSize: '0.85rem',
              color:
                isTraining
                  ? 'var(--accent-success)'
                  : isDone
                  ? 'var(--accent-purple-light)'
                  : 'var(--text-secondary)',
            }}
          >
            {status}
          </span>
        </div>
      </div>
    </div>
  );
}
