import {
  type Vocab,
  UNK_ID,
  PAD_ID,
  SOS_ID,
  EOS_ID,
  SPECIAL_TOKENS,
} from './vocab';

/** A single character paired with its vocabulary ID, useful for visualization. */
export interface CharLabel {
  char: string;
  id: number;
}

/** The set of IDs that correspond to special tokens. */
const SPECIAL_IDS = new Set<number>([PAD_ID, SOS_ID, EOS_ID, UNK_ID]);

/**
 * Character-level tokenizer that converts between text and integer sequences
 * using a fixed `Vocab`.
 */
export class Tokenizer {
  private readonly _vocab: Vocab;

  constructor(vocab: Vocab) {
    this._vocab = vocab;
  }

  /** Returns the underlying Vocab object. */
  get vocab(): Vocab {
    return this._vocab;
  }

  /** Returns the vocabulary size (number of unique tokens). */
  get vocabSize(): number {
    return this._vocab.size;
  }

  /**
   * Converts a string to a sequence of integer IDs.
   * Characters not present in the vocabulary are mapped to `<unk>`.
   */
  encode(text: string): number[] {
    const ids: number[] = [];
    for (const ch of text) {
      ids.push(this._vocab.charToId.get(ch) ?? UNK_ID);
    }
    return ids;
  }

  /**
   * Converts a sequence of integer IDs back to a string.
   * Special tokens (`<pad>`, `<sos>`, `<eos>`, `<unk>`) are included as
   * their tag representations (e.g. `"<pad>"`).  This is useful for
   * debugging and inspection.
   */
  decode(ids: number[]): string {
    const chars: string[] = [];
    for (const id of ids) {
      const ch = this._vocab.idToChar.get(id);
      if (ch === undefined) {
        chars.push(SPECIAL_TOKENS.UNK);
      } else {
        chars.push(ch);
      }
    }
    return chars.join('');
  }

  /**
   * Like `decode`, but strips all special tokens from the output so the
   * result contains only real characters.
   */
  decodeClean(ids: number[]): string {
    const chars: string[] = [];
    for (const id of ids) {
      if (SPECIAL_IDS.has(id)) {
        continue;
      }
      const ch = this._vocab.idToChar.get(id);
      if (ch !== undefined) {
        chars.push(ch);
      }
    }
    return chars.join('');
  }

  /**
   * Encodes text and returns each character paired with its ID.
   * Useful for step-by-step visualization of the tokenization process.
   */
  encodeWithLabels(text: string): CharLabel[] {
    const result: CharLabel[] = [];
    for (const ch of text) {
      result.push({
        char: ch,
        id: this._vocab.charToId.get(ch) ?? UNK_ID,
      });
    }
    return result;
  }
}
