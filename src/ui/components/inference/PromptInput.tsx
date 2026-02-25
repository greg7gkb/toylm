import { useState } from 'react';
import { SamplerConfig } from '../../../core/inference/sampler';

interface Props {
  onGenerate: (prompt: string, maxTokens: number) => void;
  disabled: boolean;
  samplerConfig: SamplerConfig;
  onSamplerConfigChange: (config: Partial<SamplerConfig>) => void;
}

export function PromptInput({ onGenerate, disabled, samplerConfig, onSamplerConfigChange }: Props) {
  const [prompt, setPrompt] = useState('Twinkle twinkle');
  const [maxTokens, setMaxTokens] = useState(30);

  function handleGenerate() {
    if (prompt.trim().length > 0) {
      onGenerate(prompt, maxTokens);
    }
  }

  function handleKeyDown(e: React.KeyboardEvent) {
    if (e.key === 'Enter' && (e.metaKey || e.ctrlKey) && !disabled) {
      handleGenerate();
    }
  }

  return (
    <div className="card">
      <div className="card-title">Prompt</div>
      <div className="card-content">
        {/* Prompt textarea */}
        <textarea
          className="textarea"
          value={prompt}
          onChange={(e) => setPrompt(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder="Enter prompt text..."
          disabled={disabled}
          rows={3}
          style={{ marginBottom: 12 }}
        />

        {/* Max tokens */}
        <div className="control-group" style={{ marginBottom: 16 }}>
          <label>Max Tokens</label>
          <input
            type="number"
            value={maxTokens}
            onChange={(e) => {
              const v = Math.max(1, Math.min(200, Number(e.target.value) || 1));
              setMaxTokens(v);
            }}
            min={1}
            max={200}
            disabled={disabled}
            style={{
              width: '100%',
              padding: '0.35rem 0.5rem',
              fontFamily: 'var(--font-mono)',
              fontSize: '0.85rem',
              background: 'var(--bg-input)',
              color: 'var(--text-primary)',
              border: '1px solid var(--border-color)',
              borderRadius: 'var(--border-radius-sm)',
              outline: 'none',
            }}
          />
        </div>

        {/* Sampler config */}
        <div style={{ marginBottom: 16 }}>
          <div
            style={{
              fontSize: '0.78rem',
              color: 'var(--text-secondary)',
              fontWeight: 500,
              textTransform: 'uppercase',
              letterSpacing: '0.04em',
              marginBottom: 8,
            }}
          >
            Sampling
          </div>

          {/* Temperature */}
          <div className="control-group" style={{ marginBottom: 10 }}>
            <label>
              Temperature:{' '}
              <span style={{ color: 'var(--text-primary)', fontFamily: 'var(--font-mono)' }}>
                {samplerConfig.temperature.toFixed(1)}
              </span>
            </label>
            <input
              type="range"
              className="slider"
              min={0.1}
              max={2.0}
              step={0.1}
              value={samplerConfig.temperature}
              onChange={(e) => onSamplerConfigChange({ temperature: Number(e.target.value) })}
              disabled={disabled}
            />
          </div>

          {/* Top-K */}
          <div className="control-group" style={{ marginBottom: 10 }}>
            <label>
              Top-K:{' '}
              <span style={{ color: 'var(--text-primary)', fontFamily: 'var(--font-mono)' }}>
                {samplerConfig.topK === 0 ? 'off' : samplerConfig.topK}
              </span>
            </label>
            <input
              type="range"
              className="slider"
              min={0}
              max={50}
              step={1}
              value={samplerConfig.topK}
              onChange={(e) => onSamplerConfigChange({ topK: Number(e.target.value) })}
              disabled={disabled}
            />
          </div>

          {/* Top-P */}
          <div className="control-group" style={{ marginBottom: 10 }}>
            <label>
              Top-P:{' '}
              <span style={{ color: 'var(--text-primary)', fontFamily: 'var(--font-mono)' }}>
                {samplerConfig.topP >= 1.0 ? 'off' : samplerConfig.topP.toFixed(2)}
              </span>
            </label>
            <input
              type="range"
              className="slider"
              min={0.1}
              max={1.0}
              step={0.05}
              value={samplerConfig.topP}
              onChange={(e) => onSamplerConfigChange({ topP: Number(e.target.value) })}
              disabled={disabled}
            />
          </div>
        </div>

        {/* Generate button */}
        <button
          className="btn btn-primary"
          onClick={handleGenerate}
          disabled={disabled || prompt.trim().length === 0}
          style={{ width: '100%' }}
        >
          {disabled ? 'Generating...' : 'Generate'}
        </button>
      </div>
    </div>
  );
}
