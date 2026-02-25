import { EmbeddingStep } from '../../../../core/types';
import { TensorDisplay } from '../../shared/TensorDisplay';
import { VectorBar } from '../../shared/VectorBar';
import { StepCard } from '../../shared/StepCard';

interface Props {
  step: EmbeddingStep;
  isActive?: boolean;
}

export function PositionalViz({ step, isActive }: Props) {
  const peData = step.positionalEncoding.data;
  const firstRow = peData.length > 0 ? peData[0] : [];
  const dimLabels = firstRow.map((_, i) => `d${i}`);

  return (
    <StepCard
      title="Positional Encoding"
      description="Sinusoidal positional encoding injects sequence-position information into the embeddings. Even dimensions use sin(pos / 10000^(2i/d)) and odd dimensions use cos(pos / 10000^(2i/d)). This creates a unique pattern for each position that the model can learn to interpret as order."
      isActive={isActive}
    >
      <div style={{ marginBottom: 16 }}>
        <TensorDisplay
          data={peData}
          label={`Positional Encoding ${formatShape(step.positionalEncoding.shape)}`}
          colorScheme="diverging"
          width={560}
          height={220}
        />
      </div>

      {firstRow.length > 0 && (
        <div>
          <div
            style={{
              fontWeight: 600,
              fontSize: 13,
              marginBottom: 4,
              color: 'var(--text-secondary)',
            }}
          >
            Position 0 vector
          </div>
          <div className="bar-chart">
            <VectorBar
              data={firstRow}
              labels={dimLabels}
              width={560}
              height={160}
              color="#4361ee"
              showLabels={firstRow.length <= 32}
            />
          </div>
        </div>
      )}
    </StepCard>
  );
}

function formatShape(shape: [number, number]): string {
  return `[${shape[0]}, ${shape[1]}]`;
}
