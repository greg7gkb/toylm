import { useMemo } from 'react';
import { SamplingStep } from '../../../../core/types';
import { VectorBar } from '../../shared/VectorBar';
import { StepCard } from '../../shared/StepCard';

interface Props {
  step: SamplingStep;
  isActive?: boolean;
}

const MAX_BARS = 15;

/**
 * Extracts the top-N tokens by probability from a full distribution,
 * returning their indices, values, and labels (as ID strings, since
 * the SamplingStep only carries full probability arrays without token
 * strings — the label decoding is left to the parent if needed).
 */
function topN(probs: number[], n: number) {
  const indexed = probs.map((p, i) => ({ p, i }));
  indexed.sort((a, b) => b.p - a.p);
  return indexed.slice(0, n);
}

export function SamplingViz({ step, isActive }: Props) {
  const origTop = useMemo(() => topN(step.originalProbs, MAX_BARS), [step.originalProbs]);
  const adjTop = useMemo(() => topN(step.adjustedProbs, MAX_BARS), [step.adjustedProbs]);

  const origData = origTop.map((t) => t.p);
  const origLabels = origTop.map((t) => `id:${t.i}`);
  const origHighlightIdx = origTop.findIndex((t) => t.i === step.sampledTokenId);

  const adjData = adjTop.map((t) => t.p);
  const adjLabels = adjTop.map((t) => `id:${t.i}`);
  const adjHighlightIdx = adjTop.findIndex((t) => t.i === step.sampledTokenId);

  return (
    <StepCard
      title="Sampling"
      description="The final token is selected from the probability distribution using the configured sampling strategy. Temperature controls randomness (higher = more random). Top-k restricts to the k most likely tokens. Top-p (nucleus sampling) restricts to the smallest set of tokens whose cumulative probability exceeds p."
      isActive={isActive}
    >
      {/* Sampler configuration */}
      <div
        style={{
          display: 'flex',
          gap: 16,
          marginBottom: 16,
          flexWrap: 'wrap',
        }}
      >
        <ConfigBadge label="Temperature" value={step.temperature.toFixed(2)} />
        <ConfigBadge
          label="Top-k"
          value={step.topK === 0 ? 'off' : String(step.topK)}
        />
        <ConfigBadge
          label="Top-p"
          value={step.topP >= 1.0 ? 'off' : step.topP.toFixed(2)}
        />
      </div>

      {/* Original distribution */}
      <div style={{ marginBottom: 20 }}>
        <div
          style={{
            fontWeight: 600,
            fontSize: 13,
            marginBottom: 4,
            color: 'var(--text-secondary)',
          }}
        >
          Original distribution (after temperature)
        </div>
        <div className="bar-chart">
          <VectorBar
            data={origData}
            labels={origLabels}
            width={560}
            height={180}
            color="#4361ee"
            showLabels={true}
            highlightIndex={origHighlightIdx >= 0 ? origHighlightIdx : undefined}
          />
        </div>
      </div>

      {/* Adjusted distribution */}
      <div style={{ marginBottom: 20 }}>
        <div
          style={{
            fontWeight: 600,
            fontSize: 13,
            marginBottom: 4,
            color: 'var(--text-secondary)',
          }}
        >
          Adjusted distribution (after top-k / top-p)
        </div>
        <div className="bar-chart">
          <VectorBar
            data={adjData}
            labels={adjLabels}
            width={560}
            height={180}
            color="#2ec4b6"
            showLabels={true}
            highlightIndex={adjHighlightIdx >= 0 ? adjHighlightIdx : undefined}
          />
        </div>
      </div>

      {/* Sampled token callout */}
      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          gap: 12,
          padding: '10px 16px',
          background: 'rgba(114, 9, 183, 0.12)',
          borderRadius: 6,
          border: '1px solid rgba(114, 9, 183, 0.3)',
        }}
      >
        <div
          style={{
            fontWeight: 700,
            fontSize: '1rem',
            color: 'var(--accent-purple-light)',
          }}
        >
          Sampled:
        </div>
        <span
          style={{
            fontFamily: 'var(--font-mono)',
            fontSize: '1.1rem',
            color: 'var(--text-primary)',
            padding: '2px 8px',
            background: 'rgba(114, 9, 183, 0.25)',
            borderRadius: 4,
          }}
        >
          &lsquo;{displayChar(step.sampledToken)}&rsquo;
        </span>
        <span
          style={{
            fontFamily: 'var(--font-mono)',
            fontSize: '0.78rem',
            color: 'var(--text-muted)',
          }}
        >
          (ID: {step.sampledTokenId})
        </span>
      </div>
    </StepCard>
  );
}

function ConfigBadge({ label, value }: { label: string; value: string }) {
  return (
    <div
      style={{
        display: 'flex',
        alignItems: 'center',
        gap: 6,
        padding: '4px 10px',
        background: 'var(--bg-secondary)',
        borderRadius: 4,
        border: '1px solid var(--border-color)',
        fontSize: '0.78rem',
        fontFamily: 'var(--font-mono)',
      }}
    >
      <span style={{ color: 'var(--text-muted)' }}>{label}:</span>
      <span style={{ color: 'var(--text-primary)', fontWeight: 600 }}>{value}</span>
    </div>
  );
}

function displayChar(ch: string): string {
  if (ch === ' ') return '\u2423';
  if (ch === '\n') return '\u21B5';
  if (ch === '\t') return '\u21E5';
  if (ch.startsWith('<') && ch.endsWith('>')) return ch;
  return ch;
}
