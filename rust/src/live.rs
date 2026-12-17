// Opt-in processing for short WX1 caption requests. Never deduplicate across requests.
use candle_core::Result;
use regex::Regex;
use std::sync::LazyLock;

fn looping(s: &str) -> bool {
    let words: Vec<_> = s
        .split(|c: char| !c.is_alphanumeric() && c != '\'')
        .filter(|s| !s.is_empty())
        .map(str::to_lowercase)
        .collect();
    // Require several adjacent cycles. Real announcements recur with longer periods.
    (1..=20).any(|n| {
        let copies = if n <= 2 { 6 } else { 4 };
        words
            .windows(n * copies)
            .any(|win| win[n..] == win[..win.len() - n])
    })
}
fn sparse(s: &str, len: usize) -> bool {
    !s.is_empty() && s.split_whitespace().count() * 16000 < len && len >= 64000
}
fn fragile(s: &str) -> bool {
    static CUE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)\b(cancel\w*|not|no|never|without|warning|watch|advisory|effect|expired)\b|n['’]t\b").unwrap()
    });
    CUE.is_match(s)
}
pub fn decode(
    x: &[f32],
    short: bool,
    mut infer: impl FnMut(&[f32]) -> Result<String>,
    mut frozen: impl FnMut(&[f32]) -> Result<String>,
) -> Result<String> {
    let shifted = |ms: usize| {
        let mut padded = vec![0f32; ms * 16];
        padded.extend_from_slice(x);
        padded
    };
    let first = if short {
        infer(&shifted(250))?
    } else {
        infer(x)?
    };
    // Two different station wind reports in a short clip can mean that the
    // decoder completed a second observation past the end of the audio.
    if short && x.len() <= 96000 && !fragile(&first) {
        static OBS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)\bwinds? were\b").unwrap());
        if let Some(second) = OBS.find_iter(&first).nth(1) {
            let check = frozen(x)?;
            if !check.is_empty()
                && !fragile(&check)
                && !looping(&check)
                && OBS.find_iter(&check).count() == 1
                && digits(&check) == digits(&first[..second.start()])
            {
                return Ok(first[..second.start()]
                    .trim_end_matches([' ', ','])
                    .to_owned());
            }
        }
    }
    // Near a frame boundary a decoder may finish a range that was never spoken.
    // Prefer the independently decoded prefix only when every prefix word agrees.
    if short && x.len() <= 96000 && !fragile(&first) && !looping(&first) {
        static RANGE: LazyLock<Regex> = LazyLock::new(|| {
            Regex::new(r"(?i)\b(?:lower|mid|upper)[ -]+to[ -]+(?:lower|mid|upper)[ -]+(?:\d+s|[a-z]+ies|teens)[.!?, ]*$").unwrap()
        });
        static BAD_PRESSURE: LazyLock<Regex> = LazyLock::new(|| {
            Regex::new(r"(?i)\bpressure\b.{0,18}\b\d{2}\.\s+to\s+\d+ inches\b").unwrap()
        });
        static PRESSURE: LazyLock<Regex> = LazyLock::new(|| {
            Regex::new(r"(?i)\bpressure\b.{0,18}\b\d{2}\.\d{2} inches\b").unwrap()
        });
        if RANGE.is_match(&first) || BAD_PRESSURE.is_match(&first) {
            let alt = frozen(&shifted(250))?;
            if !fragile(&alt) && !looping(&alt) && !sparse(&alt, x.len()) {
                if BAD_PRESSURE.is_match(&first) && PRESSURE.is_match(&alt) {
                    let check = frozen(&shifted(500))?;
                    if PRESSURE.is_match(&check)
                        && digits(&check) == digits(&alt)
                        && !fragile(&check)
                        && !looping(&check)
                    {
                        return Ok(alt);
                    }
                } else if RANGE.is_match(&first) && shorter_range(&first, &alt) {
                    return Ok(alt);
                }
            }
        }
    }
    let looped = looping(&first);
    let fragment = matches!(
        first.to_ascii_lowercase().trim_end_matches(['.', ',']),
        "the" | "a" | "and"
    );
    if short && fragment && x.len() <= 48000 {
        return Ok(String::new());
    }
    let suspicious_number = short && first.contains(|c: char| c.is_ascii_digit()) && long_gap(x);
    if !looped && (fragile(&first) || (!sparse(&first, x.len()) && !suspicious_number)) {
        return Ok(first);
    }
    // A weather projection can amplify an incipient loop or force premature EOT.
    // Reuse the frozen backbone. Never assemble text from two candidate strings.
    let alt = frozen(&shifted(250))?;
    let usable = |s: &str| !s.is_empty() && !looping(s) && !sparse(s, x.len()) && !fragile(s);
    if usable(&alt) && (!suspicious_number || digits(&alt) == digits(&first)) {
        return Ok(alt);
    }
    let check = frozen(&shifted(500))?;
    if usable(&check)
        && (!suspicious_number
            || (usable(&alt) && digits(&alt) == digits(&check))
            || digits(&first) == digits(&check))
    {
        return Ok(check);
    }
    if looped || fragment || suspicious_number {
        Ok(String::new())
    } else {
        Ok(first)
    }
}
fn shorter_range(full: &str, alt: &str) -> bool {
    fn terms(s: &str) -> Vec<String> {
        s.split(|c: char| !c.is_alphanumeric())
            .filter(|v| !v.is_empty())
            .map(str::to_lowercase)
            .collect()
    }
    let a = terms(full);
    let b = terms(alt);
    b.len() >= 5 && a.len() == b.len() + 3 && a.starts_with(&b) && a[b.len()] == "to"
}
fn digits(s: &str) -> Vec<&str> {
    s.split(|c: char| !c.is_ascii_digit())
        .filter(|x| !x.is_empty())
        .collect()
}
fn power(x: &[f32]) -> f32 {
    let mean = x.iter().sum::<f32>() / x.len() as f32;
    x.iter().map(|v| (v - mean).powi(2)).sum()
}
fn long_gap(x: &[f32]) -> bool {
    let power: Vec<f32> = x.as_chunks::<1600>().0.iter().map(|w| power(w)).collect();
    let threshold = power.iter().copied().fold(0f32, f32::max) * 0.05;
    power.windows(16).any(|w| w.iter().all(|v| *v < threshold))
}
pub fn marine(s: &str) -> String {
    static WIND: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(
            r"(?i)\b((?:winds?|gusts?|gales?)\b[^.!?;\n]{0,48}?\b[0-9]{1,3})\s+(?:nuts|nights)\b",
        )
        .unwrap()
    });
    static SEA: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(
            r"(?i)\b(?:nuts|knott)([.,]?\s+(?:waves\b|(?:increasing|diminishing|decreasing) to \d+(?: to \d+)? knots\b))",
        )
        .unwrap()
    });
    static RANGE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)\b(\d+ to \d+)[.]? nuts (becoming|veering|backing)\b").unwrap()
    });
    static SKY: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"(?i)\b(cloudy and) bloody\b").unwrap());
    // NOAA station CHII2 and common weather homophones. Require local context.
    static CRIB: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)\b(Chicago['’]s )Harrison[ -](?:Beaver|Dever) Crib\b").unwrap()
    });
    static AIRPORT: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"(?i)\bOher Airport\b").unwrap());
    static AGENCY: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"(?i)\bNoah (All Hazards|Weather Radio)\b").unwrap());
    static AROUND: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"(?i)\b(winds?) surround (\d+)\b").unwrap());
    static WHENCE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)\bWhence were ((?:north|south|east|west)\w* at \d+ knots)\b").unwrap()
    });
    static GALES: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)\b(?:wales|scales)( to (?:3[4-9]|4[0-7]) knots)\b").unwrap()
    });
    static SHORE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)\b(?:chaboyt in|shab in|shaboogan)(,? Wisconsin to Pentwater)\b").unwrap()
    });
    let t = GALES.replace_all(s, "gales${1}");
    let t = SHORE.replace_all(&t, "Sheboygan${1}");
    let t = CRIB.replace_all(&t, "${1}Harrison-Dever Crib");
    let t = AIRPORT.replace_all(&t, "O'Hare Airport");
    let t = AGENCY.replace_all(&t, "NOAA ${1}");
    let t = AROUND.replace_all(&t, "${1} around ${2}");
    let t = WHENCE.replace_all(&t, "Winds were ${1}");
    let t = WIND.replace_all(&t, "${1} knots");
    let t = SEA.replace_all(&t, "knots${1}");
    let t = RANGE.replace_all(&t, "${1} knots ${2}");
    SKY.replace_all(&t, "${1} blustery").into_owned()
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn end_of_frame() {
        assert!(shorter_range(
            "Near steady temperatures in the mid to upper eighties.",
            "Near steady temperatures in the mid"
        ));
        assert!(!shorter_range(
            "Temperatures in the mid to upper eighties.",
            "Temperatures in the lower thirties."
        ));
        assert_eq!(marine("Wales to 35 knots."), "gales to 35 knots.");
        assert_eq!(marine("Wales to London."), "Wales to London.");
        assert_eq!(
            marine("Knott diminishing to 10 to 20 knots."),
            "knots diminishing to 10 to 20 knots."
        );
    }
    #[test]
    fn check_numbers() {
        let x = vec![0.; 96000];
        let short = "Near steady temperature in the mid";
        let full = "Near steady temperature in the mid to upper eighties.";
        assert_eq!(
            decode(&x, true, |_| Ok(full.into()), |_| Ok(short.into())).unwrap(),
            short
        );
        assert_eq!(
            decode(&x, true, |_| Ok(full.into()), |_| Ok(full.into())).unwrap(),
            full
        );
        let pressure = "The pressure was 30.28 inches and falling.";
        assert_eq!(
            decode(
                &x,
                true,
                |_| Ok("The pressure was 30. to 8 inches and falling.".into()),
                |_| Ok(pressure.into())
            )
            .unwrap(),
            pressure
        );
    }
    #[test]
    fn station_terms() {
        assert_eq!(
            marine("Chicago's Harrison Beaver Crib"),
            "Chicago's Harrison-Dever Crib"
        );
        assert_eq!(marine("Beaver County"), "Beaver County");
        assert_eq!(marine("Oher Airport"), "O'Hare Airport");
        assert_eq!(marine("Noah All Hazards Radio"), "NOAA All Hazards Radio");
        assert!(looping("Chicago-Mexico-Mexico-Mexico-Mexico-Mexico-Mexico"));
    }
    #[test]
    fn preserve() {
        assert!(!looping("Partly cloudy Sunday. Partly cloudy Monday."));
        assert!(!looping(
            "Tornado warning. Tornado warning. Tornado warning."
        ));
        assert!(looping(&"This station is still in place. ".repeat(4)));
        assert!(looping(&"mid to ".repeat(10)));
        assert_eq!(
            marine("Northwest winds 10 to 15 nuts."),
            "Northwest winds 10 to 15 knots."
        );
        assert_eq!(marine("Nuts. Waves."), "knots. Waves.");
        assert_eq!(
            marine("winds 5 to 10 nights becoming west"),
            "winds 5 to 10 knots becoming west"
        );
        assert_eq!(marine("Nights will be cold."), "Nights will be cold.");
        assert_eq!(marine("We counted 15 nuts."), "We counted 15 nuts.");
    }
    #[test]
    fn dc_and_pause() {
        let mut x = vec![0.25; 96000];
        for (i, sample) in x.iter_mut().take(16000).enumerate() {
            *sample += if i % 2 == 0 { 0.02 } else { -0.02 }
        }
        assert!(long_gap(&x));
        assert!(!long_gap(&x[..16000]));
    }
    #[test]
    fn recover() {
        let x = vec![0.; 96000];
        let good = "Waves two to four feet building to seven feet.";
        assert_eq!(
            decode(&x, true, |_| Ok("The".into()), |_| Ok(good.into())).unwrap(),
            good
        );
        assert_eq!(
            decode(
                &x,
                true,
                |_| Ok("still in place ".repeat(8)),
                |_| Ok(good.into())
            )
            .unwrap(),
            good
        );
    }
    #[test]
    fn unresolved() {
        let x = vec![0.; 96000];
        assert_eq!(
            decode(
                &x,
                true,
                |_| Ok("still in place ".repeat(8)),
                |_| Ok(String::new())
            )
            .unwrap(),
            ""
        );
        assert_eq!(
            decode(&x, true, |_| Ok("Not cancelled".into()), |_| panic!()).unwrap(),
            "Not cancelled"
        );
    }
}
