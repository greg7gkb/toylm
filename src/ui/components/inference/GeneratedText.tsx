interface Props {
  prompt: string;
  generatedText: string;
  currentTokenIndex: number;
}

/**
 * Palette of subtle background colors for distinguishing generated characters.
 */
const CHAR_COLORS = [
  'rgba(67, 97, 238, 0.25)',
  'rgba(114, 9, 183, 0.25)',
  'rgba(46, 196, 182, 0.25)',
  'rgba(230, 57, 70, 0.20)',
  'rgba(241, 196, 15, 0.20)',
  'rgba(76, 175, 80, 0.25)',
  'rgba(255, 138, 101, 0.25)',
  'rgba(149, 117, 205, 0.25)',
];

const HIGHLIGHT_BG = 'rgba(67, 97, 238, 0.55)';

export function GeneratedText({ prompt, generatedText, currentTokenIndex }: Props) {
  // Split the generated text into individual characters for per-character coloring.
  // Each character corresponds to one generated token (character-level tokenizer).
  const chars = generatedText.split('');

  return (
    <div className="card">
      <div className="card-title">Generated Text</div>
      <div className="card-content">
        <div className="generated-text">
          {/* Prompt portion in a dimmer color */}
          <span style={{ color: 'var(--text-muted)' }}>{prompt}</span>
          {/* Generated characters with individual coloring */}
          {chars.map((ch, i) => {
            const isHighlighted = i === currentTokenIndex;
            return (
              <span
                key={i}
                style={{
                  background: isHighlighted ? HIGHLIGHT_BG : CHAR_COLORS[i % CHAR_COLORS.length],
                  borderRadius: 2,
                  padding: '0 1px',
                  color: 'var(--text-primary)',
                }}
              >
                {ch}
              </span>
            );
          })}
          {/* Blinking cursor */}
          <span className="cursor" />
        </div>
      </div>
    </div>
  );
}
