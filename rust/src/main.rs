mod audio;
mod live;
mod metaphone;
mod model;
mod names;
mod status;
use anyhow::{Context, Result, ensure};
use std::{
    env,
    io::{self, Read, Write},
    path::PathBuf,
};
fn tokens() -> Vec<&'static [u8]> {
    let mut data = include_bytes!("english.bin").as_slice();
    let mut rows = Vec::new();
    while !data.is_empty() {
        let n = data[0] as usize;
        rows.push(&data[1..=n]);
        data = &data[n + 1..];
    }
    rows
}
fn setting(name: &str, default: &str) -> String {
    env::var(name).unwrap_or_else(|_| default.into())
}
fn main() -> Result<()> {
    let rate: usize = setting("SAME_RATE", "48000").parse()?;
    let size = setting("SAME_MODEL", "medium");
    let strength: f64 = setting("SAME_ADAPT", "0.6").parse()?;
    ensure!(
        (1000..=384000).contains(&rate) && strength.is_finite(),
        "invalid rate or adapter strength"
    );
    ensure!(
        matches!(size.as_str(), "small" | "medium"),
        "expected small or medium"
    );
    let worker = match env::args_os().nth(1) {
        Some(arg) if arg == "--worker" => true,
        None => false,
        _ => anyhow::bail!("usage: wxwhisper [--worker]"),
    };
    let mut input = io::stdin().lock();
    let mut data = Vec::new();
    if !worker {
        input.read_to_end(&mut data)?;
        ensure!(data.len().is_multiple_of(2), "truncated PCM");
        if data.is_empty() {
            return Ok(());
        }
    }
    let root = PathBuf::from(setting("SAME_MODELS", "models"));
    let dev = match setting(
        "SAME_DEVICE",
        if cfg!(feature = "metal") {
            "metal"
        } else {
            "cpu"
        },
    )
    .as_str()
    {
        "cpu" => candle_core::Device::Cpu,
        "metal" => candle_core::Device::new_metal(0)?,
        _ => anyhow::bail!("expected cpu or metal"),
    };
    let path = root.join(size);
    let compact = match setting("SAME_PRECISION", "full").as_str() {
        "full" => false,
        "q8" if dev.is_cpu() => true,
        _ => anyhow::bail!("expected full or q8 (CPU only)"),
    };
    let model = model::Model::load(&path, &dev, strength, compact)
        .with_context(|| format!("loading {}", path.display()))?;
    let tokens = tokens();
    let mut corrector = names::Corrector::default();
    let correct = setting("SAME_CORRECT", "1") != "0";
    let live = setting("SAME_LIVE", "0") == "1";
    let mut decode = |bytes: &[u8]| -> Result<String> {
        let x = audio::pcm(bytes, rate);
        let mut parts = vec![];
        for clip in audio::chunks(&x) {
            let text = if live {
                live::decode(
                    clip,
                    x.len() <= 192000,
                    |v| model.recognize(v, &tokens),
                    |v| model.frozen(v, &tokens),
                )?
            } else {
                model.recognize(clip, &tokens)?
            };
            let text = if live && correct {
                live::marine(&text)
            } else {
                text
            };
            parts.push(if correct {
                corrector.correct(&text, &root.join("places.json.gz"))?
            } else {
                text
            });
        }
        Ok(parts
            .join(" ")
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" "))
    };
    if !worker {
        let text = decode(&data)?;
        if !text.is_empty() {
            println!("{text}");
        }
        return Ok(());
    }
    // Trigger lazy Metal compilation before promising the receiver we are ready.
    // Bypass the input silence gate. No warm-up hypothesis reaches the client.
    if setting(
        "SAME_PREWARM",
        if live && dev.is_metal() { "1" } else { "0" },
    ) == "1"
    {
        let _ = model.frozen(&[0f32; 16000], &tokens)?;
        if strength != 0.0 {
            let _ = model.recognize(&[0f32; 16000], &tokens)?;
        }
    }
    let mut output = io::stdout().lock();
    writeln!(output, "WX1")?;
    output.flush()?;
    while let Some(bytes) = frame(&mut input, rate)? {
        writeln!(output, "{}", decode(&bytes)?)?;
        output.flush()?;
    }
    Ok(())
}

// Requests are byte-counted mono s16le. One UTF-8 line per reply, including silence.
fn frame(input: &mut impl Read, rate: usize) -> Result<Option<Vec<u8>>> {
    let mut size = [0; 4];
    if input.read(&mut size[..1])? == 0 {
        return Ok(None);
    }
    input.read_exact(&mut size[1..])?;
    let len = u32::from_le_bytes(size) as usize;
    ensure!(
        len.is_multiple_of(2) && len <= rate * 2 * 301,
        "invalid WX1 frame length"
    );
    let mut bytes = vec![0; len];
    input.read_exact(&mut bytes)?;
    Ok(Some(bytes))
}

#[cfg(test)]
mod tests {
    #[test]
    fn english_decoder_vocabulary() {
        let vocab = super::tokens();
        assert_eq!(vocab.len(), 50256);
        assert_eq!(vocab[220], b" ");
        assert_eq!(vocab[464], b"The");
    }
}

#[cfg(test)]
mod protocol_tests {
    use super::*;
    #[test]
    fn multiple_frames_and_eof() {
        let mut s = &[2, 0, 0, 0, 1, 3, 0, 0, 0, 0][..];
        assert_eq!(frame(&mut s, 48000).unwrap(), Some(vec![1, 3]));
        assert_eq!(frame(&mut s, 48000).unwrap(), Some(vec![]));
        assert_eq!(frame(&mut s, 48000).unwrap(), None);
    }
    #[test]
    fn bad_lengths() {
        for mut s in [
            &[1, 0, 0, 0, 0][..],
            &[4, 0, 0, 0, 1, 2],
            &[2, 0],
            &[254, 255, 255, 255],
        ] {
            assert!(frame(&mut s, 48000).is_err());
        }
    }
}
