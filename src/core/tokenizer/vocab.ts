/**
 * Character-level vocabulary built from a corpus string.
 *
 * Every vocabulary contains four reserved special tokens at fixed positions:
 *   0 = <pad>   (padding)
 *   1 = <sos>   (start of sequence)
 *   2 = <eos>   (end of sequence)
 *   3 = <unk>   (unknown character)
 *
 * Regular characters are assigned IDs starting at 4, in sorted order.
 */

/** The four special tokens and their fixed IDs. */
export const SPECIAL_TOKENS = {
  PAD: '<pad>',
  SOS: '<sos>',
  EOS: '<eos>',
  UNK: '<unk>',
} as const;

export const PAD_ID = 0;
export const SOS_ID = 1;
export const EOS_ID = 2;
export const UNK_ID = 3;

const FIRST_CHAR_ID = 4;

/** Maps between characters and integer IDs in both directions. */
export interface Vocab {
  charToId: Map<string, number>;
  idToChar: Map<number, string>;
  size: number;
}

/**
 * Scans the corpus, collects unique characters, sorts them, and assigns
 * integer IDs.  Special tokens occupy IDs 0-3; regular characters start at 4.
 *
 * @param corpus The full text to build the vocabulary from.
 * @returns A `Vocab` object with bidirectional mappings.
 */
export function buildVocab(corpus: string): Vocab {
  // Collect unique characters from the corpus
  const charSet = new Set<string>();
  for (const ch of corpus) {
    charSet.add(ch);
  }

  // Sort characters for deterministic ID assignment
  const sortedChars = Array.from(charSet).sort();

  // Build the mappings
  const charToId = new Map<string, number>();
  const idToChar = new Map<number, string>();

  // Register special tokens at fixed positions
  charToId.set(SPECIAL_TOKENS.PAD, PAD_ID);
  charToId.set(SPECIAL_TOKENS.SOS, SOS_ID);
  charToId.set(SPECIAL_TOKENS.EOS, EOS_ID);
  charToId.set(SPECIAL_TOKENS.UNK, UNK_ID);

  idToChar.set(PAD_ID, SPECIAL_TOKENS.PAD);
  idToChar.set(SOS_ID, SPECIAL_TOKENS.SOS);
  idToChar.set(EOS_ID, SPECIAL_TOKENS.EOS);
  idToChar.set(UNK_ID, SPECIAL_TOKENS.UNK);

  // Assign IDs to corpus characters starting at FIRST_CHAR_ID
  for (let i = 0; i < sortedChars.length; i++) {
    const id = FIRST_CHAR_ID + i;
    charToId.set(sortedChars[i], id);
    idToChar.set(id, sortedChars[i]);
  }

  return {
    charToId,
    idToChar,
    size: FIRST_CHAR_ID + sortedChars.length,
  };
}
