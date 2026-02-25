import React from 'react';
import { ModelConfig } from '../../../core/model/config';

interface Props {
  config: ModelConfig;
  onChange: (config: ModelConfig) => void;
  disabled: boolean;
}

interface FieldDef {
  key: keyof ModelConfig;
  label: string;
  min: number;
  max: number;
  step: number;
}

const FIELDS: FieldDef[] = [
  { key: 'seqLength', label: 'Sequence Length', min: 16, max: 128, step: 16 },
  { key: 'embeddingDim', label: 'Embedding Dim', min: 16, max: 128, step: 16 },
  { key: 'numHeads', label: 'Attention Heads', min: 1, max: 8, step: 1 },
  { key: 'numLayers', label: 'Transformer Layers', min: 1, max: 4, step: 1 },
  { key: 'ffnHiddenDim', label: 'FFN Hidden Dim', min: 32, max: 512, step: 32 },
];

export function ModelConfigPanel({ config, onChange, disabled }: Props) {
  const handleChange = (key: keyof ModelConfig, raw: string) => {
    const value = parseInt(raw, 10);
    if (isNaN(value)) return;

    const next = { ...config, [key]: value };

    // Validate: embeddingDim must be divisible by numHeads
    if (key === 'embeddingDim' || key === 'numHeads') {
      if (next.embeddingDim % next.numHeads !== 0) {
        // Adjust numHeads down to nearest valid divisor when embeddingDim changes
        if (key === 'embeddingDim') {
          let heads = next.numHeads;
          while (heads > 1 && next.embeddingDim % heads !== 0) {
            heads--;
          }
          next.numHeads = heads;
        }
        // When numHeads changes but is invalid, don't apply
        if (key === 'numHeads' && next.embeddingDim % value !== 0) {
          return;
        }
      }
    }

    onChange(next);
  };

  const validationError =
    config.embeddingDim % config.numHeads !== 0
      ? `Embedding dim (${config.embeddingDim}) must be divisible by heads (${config.numHeads})`
      : null;

  return (
    <div className="card">
      <div className="card-title">Model Configuration</div>
      <div className="card-description" style={{ marginBottom: '0.75rem' }}>
        Hyperparameters for the transformer model. Locked once training starts.
      </div>
      <div className="config-grid" style={{ gridTemplateColumns: '1fr', gap: '0.5rem' }}>
        {FIELDS.map(({ key, label, min, max, step }) => (
          <div className="control-group" key={key}>
            <label>{label}</label>
            <input
              type="number"
              min={min}
              max={max}
              step={step}
              value={config[key]}
              disabled={disabled}
              onChange={(e) => handleChange(key, e.target.value)}
            />
          </div>
        ))}
      </div>
      {validationError && (
        <div style={{
          color: 'var(--accent-danger)',
          fontSize: '0.78rem',
          marginTop: '0.5rem',
        }}>
          {validationError}
        </div>
      )}
    </div>
  );
}
