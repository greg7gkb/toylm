import { EmbeddingStep } from '../../../../core/types';
import { TensorDisplay } from '../../shared/TensorDisplay';
import { StepCard } from '../../shared/StepCard';

interface Props {
  step: EmbeddingStep;
  isActive?: boolean;
}

export function EmbeddingViz({ step, isActive }: Props) {
  return (
    <StepCard
      title="Embedding"
      description="Each token ID is mapped to a learned embedding vector. A sinusoidal positional encoding is added so the model knows the order of tokens. The combined result is the input to the first transformer layer."
      isActive={isActive}
    >
      <div
        style={{
          display: 'flex',
          flexWrap: 'wrap',
          gap: 16,
          justifyContent: 'flex-start',
          alignItems: 'flex-start',
        }}
      >
        <div>
          <TensorDisplay
            data={step.tokenEmbeddings.data}
            label={`Token Embeddings ${formatShape(step.tokenEmbeddings.shape)}`}
            colorScheme="diverging"
            width={280}
            height={200}
          />
        </div>

        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            fontSize: '1.2rem',
            color: 'var(--text-muted)',
            fontWeight: 700,
            paddingTop: 100,
          }}
        >
          +
        </div>

        <div>
          <TensorDisplay
            data={step.positionalEncoding.data}
            label={`Positional Encoding ${formatShape(step.positionalEncoding.shape)}`}
            colorScheme="diverging"
            width={280}
            height={200}
          />
        </div>

        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            fontSize: '1.2rem',
            color: 'var(--text-muted)',
            fontWeight: 700,
            paddingTop: 100,
          }}
        >
          =
        </div>

        <div>
          <TensorDisplay
            data={step.combined.data}
            label={`Combined ${formatShape(step.combined.shape)}`}
            colorScheme="diverging"
            width={280}
            height={200}
          />
        </div>
      </div>
    </StepCard>
  );
}

function formatShape(shape: [number, number]): string {
  return `[${shape[0]}, ${shape[1]}]`;
}
