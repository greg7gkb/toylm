import React, { useMemo } from 'react';

interface Props {
  corpus: string;
  onChange: (corpus: string) => void;
  disabled: boolean;
}

export function CorpusEditor({ corpus, onChange, disabled }: Props) {
  const charCount = corpus.length;

  const estimatedVocabSize = useMemo(() => {
    const unique = new Set(corpus);
    return unique.size;
  }, [corpus]);

  return (
    <div className="card">
      <div className="card-title">Training Corpus</div>
      <div className="card-description" style={{ marginBottom: '0.5rem' }}>
        Text data used to train the model. Locked once training starts.
      </div>
      <textarea
        className="textarea"
        style={{ minHeight: '140px' }}
        value={corpus}
        onChange={(e) => onChange(e.target.value)}
        disabled={disabled}
        placeholder="Paste or type training text here..."
      />
      <div
        className="flex justify-between text-xs text-muted"
        style={{ marginTop: '0.4rem' }}
      >
        <span>{charCount.toLocaleString()} chars</span>
        <span>~{estimatedVocabSize} unique chars</span>
      </div>
    </div>
  );
}
