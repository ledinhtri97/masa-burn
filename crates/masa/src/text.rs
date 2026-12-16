//! Label text for Grounding DINO.
//!
//! `clean_label_name` is the function in `masa/models/detectors/gdino_masa.py`.
//! The demo passes class text such as `"yellow_minions"` or
//! `"giraffe . lion . zebra"`.

/// Drop a parenthetical, turn underscores into spaces, and collapse one pair of
/// repeated spaces. This follows the upstream replacements in order, including
/// the single pass over `"  "`.
pub fn clean_label_name(name: &str) -> String {
    let without_paren = match (name.find('('), name.rfind(')')) {
        (Some(open), Some(close)) if open < close => {
            let mut cleaned = String::with_capacity(name.len());
            cleaned.push_str(&name[..open]);
            cleaned.push_str(&name[close + 1..]);
            cleaned
        }
        _ => name.to_string(),
    };
    let spaced = without_paren.replace('_', " ");
    spaced.replace("  ", " ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn demo_class_text_becomes_words() {
        assert_eq!(clean_label_name("yellow_minions"), "yellow minions");
        assert_eq!(clean_label_name("person"), "person");
    }

    #[test]
    fn parenthetical_is_removed_from_the_first_open_to_the_last_close() {
        assert_eq!(clean_label_name("cat (animal)"), "cat ");
        assert_eq!(clean_label_name("cat (animal) dog (pet)"), "cat ");
    }

    #[test]
    fn repeated_spaces_collapse_once() {
        assert_eq!(clean_label_name("a___b"), "a  b");
    }
}
