//! `bert-base-uncased` WordPiece and the Grounding DINO caption built from it.
//!
//! The tokenizer follows the Hugging Face `BertTokenizerFast` configuration:
//! `BertNormalizer` (drop control and format characters, split Chinese
//! characters, strip accents by NFD and removing nonspacing marks, lowercase),
//! `BertPreTokenizer` (split on whitespace and punctuation), then greedy
//! longest-match WordPiece with `##` continuations.

use std::collections::HashMap;

use unicode_normalization::char::decompose_canonical;
use unicode_properties::{GeneralCategory, GeneralCategoryGroup, UnicodeGeneralCategory};

const VOCAB: &str = include_str!("../assets/bert-base-uncased-vocab.txt");
const MAX_CHARS_PER_WORD: usize = 100;
/// `max_tokens` of the upstream `BertModel`, including `[CLS]` and `[SEP]`.
const MAX_TOKENS: usize = 256;

/// `special_tokens_list=['[CLS]', '[SEP]', '.', '?']`: tokens that end a phrase.
const PHRASE_BREAKS: [&str; 4] = ["[CLS]", "[SEP]", ".", "?"];

/// Appended to a caption that does not end with `.`, as upstream `_special_tokens`.
const CAPTION_END: &str = ". ";

pub struct Tokenizer {
    vocab: HashMap<String, i64>,
    unk: i64,
    cls: i64,
    sep: i64,
}

/// Token ids with the character span each came from. `[CLS]` and `[SEP]` have none.
pub struct Encoding {
    pub ids: Vec<i64>,
    pub spans: Vec<Option<(usize, usize)>>,
}

impl Encoding {
    /// Index of the token covering character `at`, as `BatchEncoding.char_to_token`.
    pub fn char_to_token(&self, at: usize) -> Option<usize> {
        self.spans.iter().position(|span| matches!(span, Some((s, e)) if *s <= at && at < *e))
    }
}

impl Tokenizer {
    pub fn bert_base_uncased() -> Self {
        Self::from_vocab(VOCAB)
    }

    /// One token per line; the line number is the id.
    pub fn from_vocab(text: &str) -> Self {
        let vocab: HashMap<String, i64> =
            text.lines().enumerate().map(|(i, token)| (token.to_string(), i as i64)).collect();
        let id = |token: &str| *vocab.get(token).unwrap_or_else(|| panic!("{token} not in vocab"));
        Self { unk: id("[UNK]"), cls: id("[CLS]"), sep: id("[SEP]"), vocab }
    }

    pub fn token_id(&self, token: &str) -> Option<i64> {
        self.vocab.get(token).copied()
    }

    /// `[CLS] tokens [SEP]`, truncated to 256 tokens.
    pub fn encode(&self, text: &str) -> Encoding {
        let mut ids = vec![self.cls];
        let mut spans = vec![None];
        for word in basic_words(text) {
            for (id, span) in self.word_pieces(&word) {
                ids.push(id);
                spans.push(Some(span));
            }
        }
        ids.truncate(MAX_TOKENS - 1);
        spans.truncate(MAX_TOKENS - 1);
        ids.push(self.sep);
        spans.push(None);
        Encoding { ids, spans }
    }

    fn word_pieces(&self, word: &Word) -> Vec<(i64, (usize, usize))> {
        let chars = &word.chars;
        let whole = (word.origin[0], word.origin[chars.len() - 1] + 1);
        if chars.len() > MAX_CHARS_PER_WORD {
            return vec![(self.unk, whole)];
        }
        let mut pieces = Vec::new();
        let mut start = 0;
        while start < chars.len() {
            let mut end = chars.len();
            let mut found = None;
            while start < end {
                let mut piece: String = chars[start..end].iter().collect();
                if start > 0 {
                    piece.insert_str(0, "##");
                }
                if let Some(&id) = self.vocab.get(&piece) {
                    found = Some(id);
                    break;
                }
                end -= 1;
            }
            let Some(id) = found else {
                return vec![(self.unk, whole)];
            };
            pieces.push((id, (word.origin[start], word.origin[end - 1] + 1)));
            start = end;
        }
        pieces
    }
}

/// A lowercased word and, for each of its characters, the source character index.
struct Word {
    chars: Vec<char>,
    origin: Vec<usize>,
}

fn basic_words(text: &str) -> Vec<Word> {
    let mut words = Vec::new();
    let mut current = Word { chars: Vec::new(), origin: Vec::new() };
    let flush = |current: &mut Word, words: &mut Vec<Word>| {
        if !current.chars.is_empty() {
            words.push(std::mem::replace(current, Word { chars: Vec::new(), origin: Vec::new() }));
        }
    };
    for (index, c) in text.chars().enumerate() {
        // Control, format, private-use, and unassigned characters are dropped
        // before whitespace is looked at; tab and newlines count as whitespace.
        let other = c.general_category_group() == GeneralCategoryGroup::Other
            && !matches!(c, '\t' | '\n' | '\r');
        if other || c == '\u{fffd}' {
            continue;
        }
        if c.is_whitespace() {
            flush(&mut current, &mut words);
            continue;
        }
        if is_cjk(c) {
            flush(&mut current, &mut words);
        }
        for lower in normalize(c) {
            if is_punctuation(lower) {
                flush(&mut current, &mut words);
                words.push(Word { chars: vec![lower], origin: vec![index] });
            } else {
                current.chars.push(lower);
                current.origin.push(index);
            }
        }
        if is_cjk(c) {
            flush(&mut current, &mut words);
        }
    }
    flush(&mut current, &mut words);
    words
}

/// `BertNormalizer` on one character: NFD, drop nonspacing marks, lowercase.
fn normalize(c: char) -> Vec<char> {
    let mut out = Vec::new();
    decompose_canonical(c, |d| {
        if d.general_category() != GeneralCategory::NonspacingMark {
            out.extend(d.to_lowercase());
        }
    });
    out
}

/// `BertPreTokenizer`'s split: ASCII punctuation (which includes symbols such
/// as `$` and `+`) or a Unicode punctuation category. Other symbols such as
/// `©` stay inside the word.
fn is_punctuation(c: char) -> bool {
    c.is_ascii_punctuation() || c.general_category_group() == GeneralCategoryGroup::Punctuation
}

fn is_cjk(c: char) -> bool {
    matches!(c as u32,
        0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0x20000..=0x2A6DF | 0x2A700..=0x2B73F
        | 0x2B740..=0x2B81F | 0x2B820..=0x2CEAF | 0xF900..=0xFAFF | 0x2F800..=0x2FA1F)
}

/// A text prompt as Grounding DINO sees it.
///
/// A plain string gets `". "` appended unless it already ends with `.`.
/// Upstream then picks phrases with an NLTK noun-phrase chunker; here every
/// `.`-separated part is one phrase. For class lists such as
/// `"giraffe . lion . zebra"` and single names such as `"yellow_minions"`
/// that gives the same phrases.
#[derive(Debug, Clone, PartialEq)]
pub struct Prompt {
    pub caption: String,
    pub input_ids: Vec<i64>,
    /// One per phrase, in label order.
    pub entities: Vec<String>,
    /// Token indices of each phrase. A phrase with no token scores zero.
    pub positive_tokens: Vec<Vec<usize>>,
    /// Restarts at zero after every phrase break, as
    /// `generate_masks_with_special_tokens_and_transfer_map`.
    pub position_ids: Vec<i64>,
    /// `[length, length]` row-major. `true` where two tokens are in one phrase.
    pub self_attention_mask: Vec<bool>,
}

impl Prompt {
    pub fn new(tokenizer: &Tokenizer, text: &str) -> Self {
        let caption =
            if text.ends_with('.') { text.to_string() } else { format!("{text}{CAPTION_END}") };
        let encoding = tokenizer.encode(&caption);
        let (entities, positive_tokens) = phrases(&caption, &encoding);
        let breaks: Vec<i64> =
            PHRASE_BREAKS.iter().filter_map(|token| tokenizer.token_id(token)).collect();
        let (position_ids, self_attention_mask) = phrase_masks(&encoding.ids, &breaks);
        Self {
            caption,
            input_ids: encoding.ids,
            entities,
            positive_tokens,
            position_ids,
            self_attention_mask,
        }
    }

    pub fn len(&self) -> usize {
        self.input_ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.input_ids.is_empty()
    }
}

/// Each `.`-separated part, trimmed, with its tokens found as
/// `create_positive_map` finds them, including its off-by-one retries.
fn phrases(caption: &str, encoding: &Encoding) -> (Vec<String>, Vec<Vec<usize>>) {
    let chars: Vec<char> = caption.chars().collect();
    let mut entities = Vec::new();
    let mut positive = Vec::new();
    let mut start = 0;
    for end in 0..=chars.len() {
        if end < chars.len() && chars[end] != '.' {
            continue;
        }
        let mut s = start;
        let mut e = end;
        while s < e && chars[s].is_whitespace() {
            s += 1;
        }
        while e > s && chars[e - 1].is_whitespace() {
            e -= 1;
        }
        start = end + 1;
        if s == e {
            continue;
        }
        entities.push(chars[s..e].iter().collect());
        let lookup = |at: isize| {
            if at < 0 {
                None
            } else {
                encoding.char_to_token(at as usize)
            }
        };
        let (s, e) = (s as isize, e as isize);
        let first = lookup(s).or_else(|| lookup(s + 1)).or_else(|| lookup(s + 2));
        let last = lookup(e - 1).or_else(|| lookup(e - 2)).or_else(|| lookup(e - 3));
        positive.push(match (first, last) {
            (Some(first), Some(last)) if first <= last => (first..=last).collect(),
            _ => Vec::new(),
        });
    }
    (entities, positive)
}

fn phrase_masks(ids: &[i64], breaks: &[i64]) -> (Vec<i64>, Vec<bool>) {
    let n = ids.len();
    let mut mask = vec![false; n * n];
    let mut position = vec![0_i64; n];
    for i in 0..n {
        mask[i * n + i] = true;
    }
    let mut previous = 0;
    for col in (0..n).filter(|&c| breaks.contains(&ids[c])) {
        if col == 0 || col == n - 1 {
            mask[col * n + col] = true;
            position[col] = 0;
        } else {
            for r in previous + 1..=col {
                for c in previous + 1..=col {
                    mask[r * n + c] = true;
                }
                position[r] = (r - previous - 1) as i64;
            }
        }
        previous = col;
    }
    (position, mask)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_demo_prompt_tokenizes_like_bert_base_uncased() {
        let tokenizer = Tokenizer::bert_base_uncased();
        let encoding = tokenizer.encode("yellow_minions. ");
        assert_eq!(encoding.ids, [101, 3756, 1035, 28071, 1012, 102]);
        assert_eq!(encoding.spans[3], Some((7, 14)));
    }

    #[test]
    fn a_word_outside_the_vocab_splits_into_word_pieces() {
        let encoding = Tokenizer::bert_base_uncased().encode("Unaffable");
        assert_eq!(encoding.ids, [101, 14477, 20961, 3468, 102]);
        assert_eq!(encoding.spans[1..4], [Some((0, 3)), Some((3, 6)), Some((6, 9))]);
    }

    /// Ids and character spans from `BertTokenizerFast` (`transformers` 4.38.2,
    /// `tokenizers` 0.15.2) for `bert-base-uncased`.
    #[test]
    fn text_outside_ascii_tokenizes_like_bert_tokenizer_fast() {
        type Span = (usize, usize);
        let cases: [(&str, &[i64], &[Span]); 9] = [
            ("Café crème. ", &[7668, 13675, 21382, 1012], &[(0, 4), (5, 7), (7, 10), (10, 11)]),
            (
                "người đàn ông. ",
                &[12835, 19098, 2072, 1102, 2319, 2006, 2290, 1012],
                &[(0, 2), (2, 4), (4, 5), (6, 7), (7, 9), (10, 12), (12, 13), (13, 14)],
            ),
            ("İstanbul Ångström", &[9960, 17076, 15687], &[(0, 8), (9, 12), (12, 17)]),
            (
                "zero\u{200b}width\u{ad}soft",
                &[5717, 9148, 11927, 7898, 15794],
                &[(0, 4), (5, 7), (7, 9), (9, 12), (12, 15)],
            ),
            (
                "a©b €5 x–y",
                &[1037, 29652, 2497, 1574, 2629, 1060, 1516, 1061],
                &[(0, 1), (1, 2), (2, 3), (4, 5), (5, 6), (7, 8), (8, 9), (9, 10)],
            ),
            ("東京 Tower", &[1879, 1755, 3578], &[(0, 1), (1, 2), (3, 8)]),
            ("हिंदी", &[1339, 29877, 29861, 29878], &[(0, 1), (1, 2), (3, 4), (4, 5)]),
            ("ﬁsh Ǆ", &[1984, 4095, 100], &[(0, 1), (1, 3), (4, 5)]),
            ("naïve\tRÉSUMÉ\u{301}", &[15743, 13746], &[(0, 5), (6, 12)]),
        ];
        let tokenizer = Tokenizer::bert_base_uncased();
        for (text, ids, spans) in cases {
            let encoding = tokenizer.encode(text);
            let n = encoding.ids.len();
            assert_eq!(&encoding.ids[1..n - 1], ids, "{text:?} ids");
            let got: Vec<Span> = encoding.spans[1..n - 1].iter().map(|s| s.unwrap()).collect();
            assert_eq!(got, spans, "{text:?} spans");
        }
    }

    #[test]
    fn a_class_list_gives_one_phrase_per_class() {
        let prompt = Prompt::new(&Tokenizer::bert_base_uncased(), "giraffe . lion . zebra");
        assert_eq!(prompt.caption, "giraffe . lion . zebra. ");
        assert_eq!(prompt.entities, ["giraffe", "lion", "zebra"]);
        assert_eq!(prompt.input_ids, [101, 21025, 27528, 7959, 1012, 7006, 1012, 29145, 1012, 102]);
        assert_eq!(prompt.positive_tokens, [vec![1, 2, 3], vec![5], vec![7]]);
        assert_eq!(prompt.position_ids, [0, 0, 1, 2, 3, 0, 1, 0, 1, 0]);
    }
}
