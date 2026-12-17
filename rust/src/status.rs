// Match the Python status gate. Every selected transcript is a complete decoder output.
use regex::Regex;
use std::sync::LazyLock;
type Pattern = LazyLock<Regex>;
static ALERT: Pattern = LazyLock::new(|| Regex::new(r"\b(warning|watch|advisory)\b").unwrap());
static NEG: Pattern = LazyLock::new(|| Regex::new(r"\b(never|not|no|without)\b|n['’]t\b").unwrap());
static CANCEL: Pattern = LazyLock::new(|| Regex::new(r"\bcanceled\b").unwrap());
static ACTIVE: Pattern =
    LazyLock::new(|| Regex::new(r"\b(remains?|is|still|now) in effect\b").unwrap());
static CUE: Pattern =
    LazyLock::new(|| Regex::new(r"\b(uncancel\w*|remains?|has been|was|is)\b").unwrap());
static COMPLETE: Pattern = LazyLock::new(|| Regex::new(r"\b(has been|is|was) canceled\b").unwrap());
fn words(s: &str) -> String {
    static WORD: Pattern = LazyLock::new(|| Regex::new(r"[\w'’]+").unwrap());
    WORD.find_iter(&s.to_lowercase().replace("cancelled", "canceled"))
        .map(|m| m.as_str())
        .collect::<Vec<_>>()
        .join(" ")
}
pub fn unclear(raw: &str) -> bool {
    let s = words(raw);
    ALERT.is_match(&s)
        && CUE.is_match(&s)
        && ![&NEG, &CANCEL, &ACTIVE].iter().any(|p| p.is_match(&s))
}
fn edits(a: &str, b: &str) -> usize {
    let mut row: Vec<usize> = (0..=b.split_whitespace().count()).collect();
    for x in a.split_whitespace() {
        let mut diag = row[0];
        row[0] += 1;
        for (j, y) in b.split_whitespace().enumerate() {
            let next = (diag + usize::from(x != y)).min(row[j].min(row[j + 1]) + 1);
            diag = row[j + 1];
            row[j + 1] = next;
        }
    }
    *row.last().unwrap()
}
pub fn choose<'a>(first: &'a str, votes: &'a [String]) -> &'a str {
    let norm: Vec<_> = votes.iter().map(|s| words(s)).collect();
    if !unclear(first) || norm.iter().any(|v| NEG.is_match(v)) {
        return first;
    }
    for (yes, no) in [(&CANCEL, &ACTIVE), (&ACTIVE, &CANCEL)] {
        if norm.iter().any(|v| no.is_match(v)) {
            continue;
        }
        let ids: Vec<_> = (0..norm.len())
            .filter(|&i| yes.is_match(&norm[i]) && ALERT.is_match(&norm[i]))
            .collect();
        if ids.len() < 3 {
            continue;
        }
        let best = ids
            .iter()
            .copied()
            .min_by_key(|&i| {
                (
                    !COMPLETE.is_match(&norm[i]),
                    ids.iter()
                        .map(|&j| edits(&norm[i], &norm[j]))
                        .sum::<usize>(),
                )
            })
            .unwrap();
        if words(first)
            .split_whitespace()
            .take(4)
            .eq(norm[best].split_whitespace().take(4))
        {
            return &votes[best];
        }
    }
    first
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn consensus() {
        let first = "The flash flood warning as uncancelled.";
        let yes = "The flash flood warning has been cancelled.";
        let mut votes = vec![yes.to_owned(); 5];
        assert_eq!(choose(first, &votes), yes);
        for dissent in ["It has not been cancelled", "It remains in effect"] {
            votes[0] = dissent.into();
            assert_eq!(choose(first, &votes), first);
        }
        assert_eq!(choose(first, &votes[1..3]), first);
        assert!(!unclear("The tornado warning is not cancelled."));
        assert_eq!(edits("the test case", "a test"), 2);
    }
}
