import { AttentionStep } from '../../../../core/types';
import { TensorDisplay } from '../../shared/TensorDisplay';
import { StepCard } from '../../shared/StepCard';

interface Props {
  step: AttentionStep;
  isActive?: boolean;
  tokenLabels?: string[];
}

export function AttentionViz({ step, isActive, tokenLabels }: Props) {
  const seqLen = step.weights.shape[0];

  return (
    <StepCard
      title="Self-Attention"
      description="Self-attention lets each token attend to every other token (and itself) in the sequence. The input is projected into Query, Key, and Value matrices. Attention weights are computed as softmax(QK^T / sqrt(d_k)), then applied to V to produce the output. The causal mask ensures tokens can only attend to earlier positions."
      isActive={isActive}
    >
      <div
        style={{
          fontSize: '0.82rem',
          color: 'var(--text-secondary)',
          marginBottom: 12,
          fontFamily: 'var(--font-mono)',
        }}
      >
        Layer {step.layer}, Head {step.head}
      </div>

      {/* Attention Weights — the main heatmap */}
      <div style={{ marginBottom: 20 }}>
        <div style={{ position: 'relative' }}>
          {tokenLabels && tokenLabels.length > 0 && (
            <div
              style={{
                display: 'flex',
                gap: 0,
                marginLeft: 0,
                marginBottom: 4,
              }}
            >
              {/* Y-axis label */}
              <div
                style={{
                  writingMode: 'vertical-rl',
                  transform: 'rotate(180deg)',
                  fontSize: '0.7rem',
                  color: 'var(--text-muted)',
                  marginRight: 6,
                  textAlign: 'center',
                }}
              >
                Query
              </div>
              <div>
                {/* X-axis token labels */}
                <div
                  style={{
                    display: 'flex',
                    marginBottom: 2,
                    paddingLeft: 0,
                  }}
                >
                  {tokenLabels.slice(0, seqLen).map((label, i) => (
                    <div
                      key={i}
                      style={{
                        width: Math.max(1, 400 / seqLen),
                        textAlign: 'center',
                        fontSize: '0.65rem',
                        fontFamily: 'var(--font-mono)',
                        color: 'var(--text-muted)',
                        overflow: 'hidden',
                      }}
                    >
                      {displayChar(label)}
                    </div>
                  ))}
                </div>
                <div style={{ display: 'flex', alignItems: 'flex-start' }}>
                  <TensorDisplay
                    data={step.weights.data}
                    label="Attention Weights"
                    colorScheme="sequential"
                    width={400}
                    height={Math.min(400, Math.max(200, seqLen * 20))}
                  />
                </div>
                {/* X-axis label */}
                <div
                  style={{
                    textAlign: 'center',
                    fontSize: '0.7rem',
                    color: 'var(--text-muted)',
                    marginTop: 2,
                  }}
                >
                  Key
                </div>
              </div>
              {/* Y-axis token labels (right side of heatmap) */}
              <div
                style={{
                  display: 'flex',
                  flexDirection: 'column',
                  marginLeft: 4,
                  justifyContent: 'flex-start',
                  paddingTop: 22, // approximate offset past the label
                }}
              >
                {tokenLabels.slice(0, seqLen).map((label, i) => (
                  <div
                    key={i}
                    style={{
                      height: Math.max(1, Math.min(400, Math.max(200, seqLen * 20)) / seqLen),
                      display: 'flex',
                      alignItems: 'center',
                      fontSize: '0.65rem',
                      fontFamily: 'var(--font-mono)',
                      color: 'var(--text-muted)',
                      overflow: 'hidden',
                    }}
                  >
                    {displayChar(label)}
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Fallback when no token labels are provided */}
          {(!tokenLabels || tokenLabels.length === 0) && (
            <TensorDisplay
              data={step.weights.data}
              label="Attention Weights"
              colorScheme="sequential"
              width={400}
              height={Math.min(400, Math.max(200, seqLen * 20))}
            />
          )}
        </div>
      </div>

      {/* Q, K, V matrices in a row */}
      <div
        style={{
          display: 'flex',
          flexWrap: 'wrap',
          gap: 16,
          marginBottom: 16,
        }}
      >
        <TensorDisplay
          data={step.Q.data}
          label={`Q ${formatShape(step.Q.shape)}`}
          colorScheme="diverging"
          width={240}
          height={160}
        />
        <TensorDisplay
          data={step.K.data}
          label={`K ${formatShape(step.K.shape)}`}
          colorScheme="diverging"
          width={240}
          height={160}
        />
        <TensorDisplay
          data={step.V.data}
          label={`V ${formatShape(step.V.shape)}`}
          colorScheme="diverging"
          width={240}
          height={160}
        />
      </div>

      {/* Attention output */}
      <TensorDisplay
        data={step.output.data}
        label={`Attention Output ${formatShape(step.output.shape)}`}
        colorScheme="diverging"
        width={400}
        height={180}
      />
    </StepCard>
  );
}

function formatShape(shape: [number, number]): string {
  return `[${shape[0]}, ${shape[1]}]`;
}

function displayChar(ch: string): string {
  if (ch === ' ') return '\u2423';
  if (ch === '\n') return '\u21B5';
  if (ch === '\t') return '\u21E5';
  return ch;
}
