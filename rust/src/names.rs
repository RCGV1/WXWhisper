//! Contextual corrections. Geographic votes are restricted to explicit location lists.
use crate::metaphone::metaphone;
use flate2::read::GzDecoder;
use regex::{Captures, Regex};
use std::{
    collections::{BTreeSet, HashMap},
    fs::File,
    path::Path,
    sync::LazyLock,
};
fn key(s: &str) -> String {
    s.chars()
        .filter(char::is_ascii_alphabetic)
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

// RapidFuzz ratio is normalized insertion/deletion similarity.
fn ratio(a: &str, b: &str) -> f64 {
    if a == b {
        return 100.;
    }
    let mut lcs = vec![0; b.len() + 1];
    for x in a.bytes() {
        let mut last = 0;
        for (i, y) in b.bytes().enumerate() {
            let prev = lcs[i + 1];
            lcs[i + 1] = if x == y { last + 1 } else { prev.max(lcs[i]) };
            last = prev;
        }
    }
    200. * lcs[b.len()] as f64 / (a.len() + b.len()) as f64
}
type Row = (String, f64, f64, String, serde_json::Value, u8);
fn distance(a: &Row, b: &Row) -> f64 {
    ((a.1 - b.1) * 111.).hypot((a.2 - b.2) * 86.)
}
struct Places {
    rows: Vec<Row>,
    index: HashMap<String, Vec<usize>>,
}
impl Places {
    fn load(path: &Path) -> anyhow::Result<Self> {
        let mut rows: Vec<Row> = serde_json::from_reader(GzDecoder::new(File::open(path)?))?;
        rows.retain(|r| r.5 == 0);
        let mut index = HashMap::<String, Vec<usize>>::new();
        for (i, r) in rows.iter().enumerate() {
            index.entry(key(&r.0)).or_default().push(i);
        }
        Ok(Self { rows, index })
    }
    fn nearby(&self, names: &[&str]) -> HashMap<String, &str> {
        let keys = names
            .iter()
            .map(|s| key(s))
            .filter(|k| k.len() >= 4)
            .collect::<BTreeSet<_>>();
        let groups = keys
            .iter()
            .filter_map(|k| self.index.get(k))
            .collect::<Vec<_>>();
        if groups.len() < 3 {
            return HashMap::new();
        }
        let votes = groups
            .iter()
            .flat_map(|g| g.iter())
            .map(|&i| {
                let p = &self.rows[i];
                (
                    p,
                    groups
                        .iter()
                        .filter(|g| g.iter().any(|&j| distance(p, &self.rows[j]) < 60.))
                        .count(),
                )
            })
            .collect::<Vec<_>>();
        let &(center, n) = votes.iter().rev().max_by_key(|v| v.1).unwrap();
        if n < 3
            || n * 100 < 55 * groups.len()
            || votes
                .iter()
                .any(|(p, v)| v + 1 >= n && distance(p, center) > 130.)
        {
            return HashMap::new();
        }
        self.rows
            .iter()
            .filter(|r| distance(r, center) < 70.)
            .map(|r| (key(&r.0), r.0.as_str()))
            .collect()
    }
}
fn best<'a>(name: &str, options: &HashMap<String, &'a str>) -> Option<&'a str> {
    let k = key(name);
    if k.len() < 4 || name.split_whitespace().count() > 4 || name.contains(char::is_numeric) {
        return None;
    }
    if let Some(&exact) = options.get(&k) {
        return (!exact.eq_ignore_ascii_case(name)).then_some(exact);
    }
    let phone = metaphone(&k);
    let mut scores = options
        .iter()
        .filter(|(t, _)| t.len().abs_diff(k.len()) <= 4)
        .map(|(t, &s)| (0.64 * ratio(&k, t) + 0.36 * ratio(&phone, &metaphone(t)), s))
        .collect::<Vec<_>>();
    scores.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let &(score, s) = scores.first()?;
    (score >= 79. && scores.get(1).is_none_or(|b| score - b.0 >= 7.)).then_some(s)
}
macro_rules! pattern {
    ($name:ident,$pat:literal) => {
        static $name: LazyLock<Regex> =
            LazyLock::new(|| Regex::new(concat!("(?i)", $pat)).unwrap());
    };
}
pattern!(FOR, r"\b(warning|watch)\s*,?\s+4([.,]\s+[a-z])");
pattern!(TIME, r"\b([1-9]|1[0-2])[.,]?([0-5]\d)\s*([ap])\.?m\b");
pattern!(ZONE, r"\b(eastern|central|mountain|pacific) delight time\b");
pattern!(
    LIST,
    r"(\blocations?\b[^.!?]{0,65}?\binclude[,:]?\s+)([^.!?]{15,600})"
);
pattern!(SEP, r",\s*(?:and\s+)?|\s+and\s+");
pattern!(
    SKIP,
    r"\b(?:cancelled|canceled|warning|watch|expires?|until|remains|issued|county|counties|parish|miles|hours|not|no|effect|advisory)\b"
);
#[derive(Default)]
pub struct Corrector(Option<Places>);
impl Corrector {
    pub fn correct(&mut self, s: &str, path: &Path) -> anyhow::Result<String> {
        let s = FOR.replace_all(s, "$1 for$2");
        let s = TIME.replace_all(&s, |m: &Captures| {
            format!("{}:{} {}M", &m[1], &m[2], m[3].to_uppercase())
        });
        let s = ZONE.replace_all(&s, "$1 Daylight Time");
        let mut result = String::new();
        let mut start = 0;
        for m in LIST.captures_iter(&s) {
            let names = SEP.split(&m[2]).collect::<Vec<_>>();
            if names.len() < 4 || SKIP.is_match(&m[2]) || !path.is_file() {
                continue;
            }
            if self.0.is_none() {
                self.0 = Some(Places::load(path)?);
            }
            let options = self.0.as_ref().unwrap().nearby(&names);
            if options.is_empty() {
                continue;
            }
            result.push_str(&s[start..m.get(2).unwrap().start()]);
            let mut separators = SEP.find_iter(&m[2]);
            for name in names {
                result.push_str(best(name.trim(), &options).unwrap_or(name));
                if let Some(sep) = separators.next() {
                    result.push_str(sep.as_str())
                }
            }
            start = m.get(0).unwrap().end();
        }
        result.push_str(&s[start..]);
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn times_and_zones() {
        let s = Corrector::default()
            .correct(
                "Watch 4, rain until 1230 a.m. Central delight time",
                Path::new(""),
            )
            .unwrap();
        assert_eq!(s, "Watch for, rain until 12:30 AM. Central Daylight Time");
    }
    #[test]
    fn conservative_spelling() {
        let known = HashMap::from([
            ("frankfort".into(), "Frankfort"),
            ("springfield".into(), "Springfield"),
        ]);
        assert_eq!(best("Frankfort", &known), None);
        assert_eq!(best("Frankfurt", &known), Some("Frankfort"));
        assert_eq!(best("Frank4", &known), None);
        assert_eq!(best("Spring Field", &known), Some("Springfield"));
    }
    #[test]
    fn close_votes_only() {
        let mut p = Places {
            rows: Vec::new(),
            index: HashMap::new(),
        };
        for lat in [30., 40.] {
            for name in ["Alpha", "Bravo", "Charlie"] {
                p.index.entry(key(name)).or_default().push(p.rows.len());
                p.rows.push((
                    name.into(),
                    lat,
                    -89.,
                    "".into(),
                    serde_json::Value::Null,
                    0,
                ));
            }
            let matches = p.nearby(&["Alpha", "Bravo", "Charlie"]);
            assert_eq!(matches.is_empty(), lat == 40.);
        }
    }
    #[test]
    #[ignore = "requires WXWhisper model directory"]
    fn release_places() {
        let path = std::path::PathBuf::from(super::super::setting("SAME_MODELS", "../models"))
            .join("places.json.gz");
        assert!(Places::load(&path).unwrap().rows.len() > 1000);
    }
}
