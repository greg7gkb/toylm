import { TokenizationStep } from '../../../../core/types';
import { StepCard } from '../../shared/StepCard';

interface Props {
  step: TokenizationStep;
  isActive?: boolean;
}

/**
 * Palette of soft background colors for distinguishing adjacent tokens.
 * Chosen to work well on a dark theme with light text overlaid.
 */
const TOKEN_COLORS = [
  'rgba(67, 97, 238, 0.35)',   // blue
  'rgba(114, 9, 183, 0.35)',   // purple
  'rgba(46, 196, 182, 0.35)',  // teal
  'rgba(230, 57, 70, 0.30)',   // red
  'rgba(241, 196, 15, 0.30)',  // gold
  'rgba(76, 175, 80, 0.35)',   // green
  'rgba(255, 138, 101, 0.35)', // coral
  'rgba(149, 117, 205, 0.35)', // lavender
];

function displayChar(ch: string): string {
  if (ch === ' ') return '\u2423';       // open-box symbol for space
  if (ch === '\n') return '\u21B5';      // return symbol for newline
  if (ch === '\t') return '\u21E5';      // tab symbol
  if (ch.startsWith('<') && ch.endsWith('>')) return ch; // special tokens
  return ch;
}

export function TokenizationViz({ step, isActive }: Props) {
  return (
    <StepCard
      title="Tokenization"
      description="The input text is split into individual character tokens. Each character is mapped to a unique integer ID from the vocabulary. Special tokens like <sos>, <eos>, <pad>, and <unk> occupy fixed positions 0-3."
      isActive={isActive}
    >
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 4, marginBottom: 12 }}>
        {step.tokens.map((tok, i) => (
          <span
            key={i}
            className="token-span"
            style={{
              background: TOKEN_COLORS[i % TOKEN_COLORS.length],
              display: 'inline-flex',
              flexDirection: 'column',
              alignItems: 'center',
              padding: '4px 6px',
              borderRadius: 4,
              minWidth: 28,
            }}
          >
            <span
              style={{
                fontFamily: 'var(--font-mono)',
                fontSize: '0.9rem',
                color: 'var(--text-primary)',
                lineHeight: 1.3,
              }}
            >
              {displayChar(tok.char)}
            </span>
            <span
              style={{
                fontFamily: 'var(--font-mono)',
                fontSize: '0.65rem',
                color: 'var(--text-muted)',
                lineHeight: 1.2,
                marginTop: 2,
              }}
            >
              {tok.id}
            </span>
          </span>
        ))}
      </div>

      <div
        style={{
          fontSize: '0.78rem',
          color: 'var(--text-secondary)',
          fontFamily: 'var(--font-mono)',
        }}
      >
        {step.tokens.length} token{step.tokens.length !== 1 ? 's' : ''}
      </div>
    </StepCard>
  );
}
