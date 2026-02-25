import { describe, it, expect } from 'vitest';
import { buildVocab, PAD_ID, SOS_ID, EOS_ID, UNK_ID, SPECIAL_TOKENS } from '../vocab';
import { Tokenizer } from '../tokenizer';

// ---------------------------------------------------------------------------
// buildVocab
// ---------------------------------------------------------------------------
describe('buildVocab', () => {
  it('should place special tokens at positions 0-3', () => {
    const vocab = buildVocab('abc');
    expect(vocab.charToId.get(SPECIAL_TOKENS.PAD)).toBe(PAD_ID);
    expect(vocab.charToId.get(SPECIAL_TOKENS.SOS)).toBe(SOS_ID);
    expect(vocab.charToId.get(SPECIAL_TOKENS.EOS)).toBe(EOS_ID);
    expect(vocab.charToId.get(SPECIAL_TOKENS.UNK)).toBe(UNK_ID);

    expect(vocab.idToChar.get(PAD_ID)).toBe(SPECIAL_TOKENS.PAD);
    expect(vocab.idToChar.get(SOS_ID)).toBe(SPECIAL_TOKENS.SOS);
    expect(vocab.idToChar.get(EOS_ID)).toBe(SPECIAL_TOKENS.EOS);
    expect(vocab.idToChar.get(UNK_ID)).toBe(SPECIAL_TOKENS.UNK);
  });

  it('should include all unique characters from the corpus', () => {
    const vocab = buildVocab('hello world');
    const expectedChars = [' ', 'd', 'e', 'h', 'l', 'o', 'r', 'w'];
    for (const ch of expectedChars) {
      expect(vocab.charToId.has(ch)).toBe(true);
    }
  });

  it('should not duplicate characters that appear multiple times', () => {
    const vocab = buildVocab('aaabbbccc');
    // 4 special tokens + 3 unique chars (a, b, c)
    expect(vocab.size).toBe(7);
  });

  it('should assign regular char IDs starting at 4', () => {
    const vocab = buildVocab('ba');
    // Sorted order: 'a' then 'b'
    expect(vocab.charToId.get('a')).toBe(4);
    expect(vocab.charToId.get('b')).toBe(5);
  });

  it('should report the correct total size', () => {
    const vocab = buildVocab('xyz');
    // 4 special tokens + 3 unique characters
    expect(vocab.size).toBe(7);
  });

  it('should sort characters deterministically', () => {
    const vocab = buildVocab('cab');
    // Sorted: a, b, c
    expect(vocab.charToId.get('a')).toBe(4);
    expect(vocab.charToId.get('b')).toBe(5);
    expect(vocab.charToId.get('c')).toBe(6);
  });

  it('should handle an empty corpus', () => {
    const vocab = buildVocab('');
    // Only the 4 special tokens
    expect(vocab.size).toBe(4);
    expect(vocab.charToId.size).toBe(4);
    expect(vocab.idToChar.size).toBe(4);
  });
});

// ---------------------------------------------------------------------------
// Tokenizer — encode / decode
// ---------------------------------------------------------------------------
describe('Tokenizer', () => {
  const corpus = 'hello world';
  const vocab = buildVocab(corpus);
  const tokenizer = new Tokenizer(vocab);

  it('should roundtrip encode/decode for ASCII text', () => {
    const text = 'hello world';
    const ids = tokenizer.encode(text);
    const decoded = tokenizer.decodeClean(ids);
    expect(decoded).toBe(text);
  });

  it('should roundtrip single characters', () => {
    for (const ch of 'helo wrd') {
      const ids = tokenizer.encode(ch);
      expect(ids.length).toBe(1);
      expect(tokenizer.decodeClean(ids)).toBe(ch);
    }
  });

  it('should map unknown characters to <unk> ID', () => {
    // 'z' is not in 'hello world'
    const ids = tokenizer.encode('z');
    expect(ids).toEqual([UNK_ID]);
  });

  it('should map multiple unknown characters correctly', () => {
    const ids = tokenizer.encode('xyz');
    expect(ids).toEqual([UNK_ID, UNK_ID, UNK_ID]);
  });

  it('should encode a mix of known and unknown characters', () => {
    const ids = tokenizer.encode('h!');
    expect(ids[0]).toBe(vocab.charToId.get('h'));
    expect(ids[1]).toBe(UNK_ID);
  });

  it('should return an empty array for an empty string', () => {
    expect(tokenizer.encode('')).toEqual([]);
  });

  it('decode should include special token tags for debugging', () => {
    const ids = [SOS_ID, vocab.charToId.get('h')!, EOS_ID];
    const decoded = tokenizer.decode(ids);
    expect(decoded).toContain('<sos>');
    expect(decoded).toContain('h');
    expect(decoded).toContain('<eos>');
  });

  it('decodeClean should strip all special tokens', () => {
    const ids = [PAD_ID, SOS_ID, vocab.charToId.get('h')!, EOS_ID, UNK_ID];
    const decoded = tokenizer.decodeClean(ids);
    expect(decoded).toBe('h');
  });

  it('vocabSize should match vocab.size', () => {
    expect(tokenizer.vocabSize).toBe(vocab.size);
  });
});

// ---------------------------------------------------------------------------
// Tokenizer — encodeWithLabels
// ---------------------------------------------------------------------------
describe('Tokenizer.encodeWithLabels', () => {
  const corpus = 'abcdef';
  const vocab = buildVocab(corpus);
  const tokenizer = new Tokenizer(vocab);

  it('should return correct char/id pairs', () => {
    const labels = tokenizer.encodeWithLabels('bad');
    expect(labels).toEqual([
      { char: 'b', id: vocab.charToId.get('b')! },
      { char: 'a', id: vocab.charToId.get('a')! },
      { char: 'd', id: vocab.charToId.get('d')! },
    ]);
  });

  it('should label unknown characters with the <unk> ID', () => {
    const labels = tokenizer.encodeWithLabels('z');
    expect(labels).toEqual([{ char: 'z', id: UNK_ID }]);
  });

  it('should return an empty array for empty input', () => {
    expect(tokenizer.encodeWithLabels('')).toEqual([]);
  });

  it('should have one entry per character', () => {
    const text = 'face';
    const labels = tokenizer.encodeWithLabels(text);
    expect(labels.length).toBe(text.length);
    for (let i = 0; i < text.length; i++) {
      expect(labels[i].char).toBe(text[i]);
    }
  });
});
