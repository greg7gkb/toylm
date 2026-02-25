import { useMemo } from 'react';
import { LogitsStep } from '../../../../core/types';
import { VectorBar } from '../../shared/VectorBar';
import { StepCard } from '../../shared/StepCard';

interface Props {
  step: LogitsStep;
  isActive?: boolean;
}

const MAX_BARS = 10;

export function LogitsViz({ step, isActive }: Props) {
  // Sort top tokens by probability descending and take at most MAX_BARS
  const sorted = useMemo(() => {
    return [...step.topTokens].sort((a, b) => b.prob - a.prob).slice(0, MAX_BARS);
  }, [step.topTokens]);

  const barData = sorted.map((t) => t.prob);
  const barLabels = sorted.map((t) => displayChar(t.token));

  return (
    <StepCard
      title="Logits & Softmax"
      description="The final layer's output is projected to the vocabulary size to produce raw logits for each token. Softmax converts these into a probability distribution. Shown here are the top tokens ranked by their probability of being the next token in the sequence."
      isActive={isActive}
    >
      {/* Bar chart */}
      <div className="bar-chart" style={{ marginBottom: 12 }}>
        <VectorBar
          data={barData}
          labels={barLabels}
          width={560}
          height={220}
          color="#7209b7"
          showLabels={true}
          sortDescending={false}
        />
      </div>

      {/* Detailed table of top tokens */}
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'auto auto auto',
          gap: '2px 16px',
          fontSize: '0.78rem',
          fontFamily: 'var(--font-mono)',
          color: 'var(--text-secondary)',
        }}
      >
        <div style={{ fontWeight: 600, color: 'var(--text-muted)', paddingBottom: 4 }}>
          Token
        </div>
        <div style={{ fontWeight: 600, color: 'var(--text-muted)', paddingBottom: 4 }}>
          ID
        </div>
        <div style={{ fontWeight: 600, color: 'var(--text-muted)', paddingBottom: 4 }}>
          Probability
        </div>
        {sorted.map((t, i) => (
          <Row key={i} token={t.token} id={t.id} prob={t.prob} />
        ))}
      </div>
    </StepCard>
  );
}

function Row({ token, id, prob }: { token: string; id: number; prob: number }) {
  return (
    <>
      <div
        style={{
          padding: '2px 6px',
          borderRadius: 3,
          background: 'rgba(114, 9, 183, 0.15)',
        }}
      >
        {displayChar(token)}
      </div>
      <div>{id}</div>
      <div>{(prob * 100).toFixed(2)}%</div>
    </>
  );
}

function displayChar(ch: string): string {
  if (ch === ' ') return '\u2423';
  if (ch === '\n') return '\u21B5';
  if (ch === '\t') return '\u21E5';
  if (ch.startsWith('<') && ch.endsWith('>')) return ch;
  return ch;
}
