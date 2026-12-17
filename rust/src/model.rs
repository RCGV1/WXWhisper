//! English Whisper with MLX layout, tied embeddings and the WXWhisper residual adapter.
use candle_core::{DType, Device, Module, Result, Tensor};
use candle_nn::{LayerNorm, Linear, VarBuilder, layer_norm, linear, linear_no_bias, ops};
use std::path::Path;

use candle_core::quantized::{GgmlDType, QMatMul, QTensor};

fn matrix(t: Tensor, compact: bool) -> Result<QMatMul> {
    if compact {
        QMatMul::from_qtensor(QTensor::quantize(&t, GgmlDType::Q8_0)?)
    } else {
        Ok(QMatMul::Tensor(t))
    }
}

struct Projection {
    weight: QMatMul,
    bias: Option<Tensor>,
}
impl Projection {
    fn new(layer: Linear, compact: bool) -> Result<Self> {
        Ok(Self {
            weight: matrix(layer.weight().clone(), compact)?,
            bias: layer.bias().cloned(),
        })
    }
}
impl Module for Projection {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        // Decode single tokens directly in Q8. Use GEMM for the 1500-frame
        // encoder, expanding only the current matrix while it is in use.
        let y = match &self.weight {
            QMatMul::QTensor(w) if x.dim(0)? > 1 => x.matmul(&w.dequantize(x.device())?.t()?)?,
            w => w.forward(x)?,
        };
        match &self.bias {
            Some(b) => y.broadcast_add(b),
            None => Ok(y),
        }
    }
}
type Kv = (Tensor, Tensor);
struct Attention {
    q: Projection,
    k: Projection,
    v: Projection,
    out: Projection,
    norm: LayerNorm,
}
fn heads(t: Tensor) -> Result<Tensor> {
    let (n, d) = t.dims2()?;
    t.reshape((n, d / 64, 64))?.transpose(0, 1)?.contiguous()
}
impl Attention {
    fn new(vb: VarBuilder, d: usize, name: &str, compact: bool) -> Result<Self> {
        let p = vb.pp(name);
        Ok(Self {
            q: Projection::new(linear(d, d, p.pp("query"))?, compact)?,
            k: Projection::new(linear_no_bias(d, d, p.pp("key"))?, compact)?,
            v: Projection::new(linear(d, d, p.pp("value"))?, compact)?,
            out: Projection::new(linear(d, d, p.pp("out"))?, compact)?,
            norm: layer_norm(d, 1e-5, vb.pp(format!("{name}_ln")))?,
        })
    }
    fn project(&self, x: &Tensor) -> Result<Kv> {
        Ok((heads(x.apply(&self.k)?)?, heads(x.apply(&self.v)?)?))
    }
    fn apply(&self, x: &Tensor, kv: &Kv) -> Result<Tensor> {
        let q = heads(x.apply(&self.q)?)?;
        let (k, v) = kv;
        let a = if q.device().is_metal() {
            ops::sdpa(
                &q.unsqueeze(0)?,
                &k.unsqueeze(0)?,
                &v.unsqueeze(0)?,
                None,
                false,
                0.125,
                1.,
            )?
            .squeeze(0)?
        } else {
            ops::softmax_last_dim(&(q.matmul(&k.t()?)? * 0.125)?)?.matmul(v)?
        };
        a.transpose(0, 1)?
            .contiguous()?
            .reshape(x.shape())?
            .apply(&self.out)
    }
}

struct Block {
    attn: Attention,
    cross: Option<Attention>,
    norm: LayerNorm,
    up: Projection,
    down: Projection,
}
struct Cache {
    history: Option<Kv>,
    audio: Kv,
}
impl Block {
    fn new(vb: VarBuilder, d: usize, decoder: bool, compact: bool) -> Result<Self> {
        Ok(Self {
            attn: Attention::new(vb.clone(), d, "attn", compact)?,
            cross: decoder
                .then(|| Attention::new(vb.clone(), d, "cross_attn", compact))
                .transpose()?,
            norm: layer_norm(d, 1e-5, vb.pp("mlp_ln"))?,
            up: Projection::new(linear(d, d * 4, vb.pp("mlp1"))?, compact)?,
            down: Projection::new(linear(d * 4, d, vb.pp("mlp2"))?, compact)?,
        })
    }
    fn forward(&self, x: &Tensor, cache: Option<&mut Cache>) -> Result<Tensor> {
        let z = x.apply(&self.attn.norm)?;
        let mut kv = self.attn.project(&z)?;
        // Decoder consumes one token at a time, so the history is already causal.
        let x = if let (Some(c), Some(cross)) = (cache, &self.cross) {
            if let Some((k, v)) = c.history.take() {
                kv = (Tensor::cat(&[k, kv.0], 1)?, Tensor::cat(&[v, kv.1], 1)?);
            }
            let h = (x + self.attn.apply(&z, &kv)?)?;
            c.history = Some(kv);
            (&h + cross.apply(&h.apply(&cross.norm)?, &c.audio)?)?
        } else {
            (x + self.attn.apply(&z, &kv)?)?
        };
        &x + x
            .apply(&self.norm)?
            .apply(&self.up)?
            .gelu_erf()?
            .apply(&self.down)?
    }
}

// MLX stores conv weights in [out, kernel, in] order.
fn conv(x: &Tensor, w: &Linear, stride: usize) -> Result<Tensor> {
    let (n, d) = x.dims2()?;
    let padded = x.pad_with_zeros(0, 1, 1)?;
    let taps = (0..3)
        .map(|i| {
            padded
                .narrow(0, i, n)?
                .reshape((n / stride, stride, d))?
                .narrow(1, 0, 1)?
                .squeeze(1)
        })
        .collect::<Result<Vec<_>>>()?;
    Tensor::cat(&taps, 1)?.apply(w)?.gelu_erf()
}

struct Adapter {
    norm: LayerNorm,
    a: Tensor,
    b: Tensor,
    strength: f64,
}
impl Adapter {
    fn apply(&self, h: &Tensor) -> Result<Tensor> {
        let delta = h
            .to_dtype(DType::F32)?
            .apply(&self.norm)?
            .matmul(&self.a.t()?)?
            .gelu_erf()?
            .matmul(&self.b.t()?)?;
        (h.to_dtype(DType::F32)? + (delta * self.strength)?)?.to_dtype(h.dtype())
    }
}
pub struct Model {
    conv1: Linear,
    conv2: Linear,
    positions: Tensor,
    encoder: Vec<Block>,
    post: LayerNorm,
    embedding: QMatMul,
    text_positions: Tensor,
    decoder: Vec<Block>,
    norm: LayerNorm,
    adapter: Option<Adapter>,
    status: Option<Adapter>,
}

impl Model {
    pub fn load(
        path: &Path,
        device: &Device,
        strength: f64,
        compact: bool,
    ) -> anyhow::Result<Self> {
        let cfg: serde_json::Value =
            serde_json::from_slice(&std::fs::read(path.join("config.json"))?)?;
        let (d, layers) = match cfg["n_audio_state"].as_u64() {
            Some(768) => (768, 12),
            Some(1024) => (1024, 24),
            _ => anyhow::bail!("expected WXWhisper Small or Medium"),
        };
        for (key, n) in [
            ("n_mels", 80),
            ("n_audio_ctx", 1500),
            ("n_audio_head", d / 64),
            ("n_text_state", d),
            ("n_text_head", d / 64),
            ("n_audio_layer", layers),
            ("n_text_layer", layers),
            ("n_vocab", 51864),
            ("n_text_ctx", 448),
        ] {
            anyhow::ensure!(cfg[key] == n, "unsupported {key}");
        }
        let dtype = if device.is_metal() {
            DType::F16
        } else {
            DType::F32
        };
        let vb = VarBuilder::from_npz(path.join("weights.npz"), dtype, device)?;
        let enc = vb.pp("encoder");
        let dec = vb.pp("decoder");
        let filter = |name: &str, input| -> Result<Linear> {
            let p = enc.pp(name);
            Ok(Linear::new(
                p.get((d, 3, input), "weight")?.flatten_from(1)?,
                Some(p.get(d, "bias")?),
            ))
        };
        let mut pos = vec![0f32; 1500 * d];
        for j in 0..d / 2 {
            let freq = (-10000f32.ln() / (d / 2 - 1) as f32 * j as f32).exp();
            for i in 0..1500 {
                (pos[i * d + j], pos[i * d + j + d / 2]) = (i as f32 * freq).sin_cos();
            }
        }
        let blocks = |p: VarBuilder, decoder| {
            (0..layers)
                .map(|i| Block::new(p.pp("blocks").pp(i), d, decoder, compact))
                .collect::<Result<Vec<_>>>()
        };
        let load_adapter = |name: &str| -> Result<Adapter> {
            let a = VarBuilder::from_tensors(
                candle_core::safetensors::load(path.join(name), device)?,
                DType::F32,
                device,
            );
            Ok(Adapter {
                a: a.get((128, d), "a.weight")?,
                b: a.get((d, 128), "b.weight")?,
                norm: LayerNorm::new(
                    Tensor::ones(d, DType::F32, device)?,
                    Tensor::zeros(d, DType::F32, device)?,
                    1e-5,
                ),
                strength,
            })
        };
        let adapter = (strength != 0.)
            .then(|| load_adapter("weather.safetensors"))
            .transpose()?;
        let status = (adapter.is_some() && std::env::var("SAME_STATUS").as_deref() != Ok("0"))
            .then(|| load_adapter("status.safetensors"))
            .transpose()?;
        Ok(Self {
            conv1: filter("conv1", 80)?,
            conv2: filter("conv2", d)?,
            positions: Tensor::from_vec(pos, (1500, d), device)?.to_dtype(dtype)?,
            encoder: blocks(enc.clone(), false)?,
            post: layer_norm(d, 1e-5, enc.pp("ln_post"))?,
            embedding: matrix(dec.get((51864, d), "token_embedding.weight")?, compact)?,
            text_positions: dec.get((448, d), "positional_embedding")?,
            decoder: blocks(dec.clone(), true)?,
            norm: layer_norm(d, 1e-5, dec.pp("ln"))?,
            adapter,
            status,
        })
    }

    // Reuse the resident weights without either weather projection.
    pub fn frozen(&self, clip: &[f32], tokens: &[&[u8]]) -> Result<String> {
        self.decode(clip, tokens, None)
    }
    pub fn recognize(&self, clip: &[f32], tokens: &[&[u8]]) -> Result<String> {
        let first = self.decode(clip, tokens, self.adapter.as_ref())?;
        if let Some(status) = &self.status
            && clip.len() <= 256000
            && super::status::unclear(&first)
        {
            let mut votes = vec![self.decode(clip, tokens, Some(status))?];
            for n in [90, 95, 105, 110] {
                votes.push(self.decode(
                    &super::audio::resample(clip, n, 100),
                    tokens,
                    Some(status),
                )?);
            }
            return Ok(super::status::choose(&first, &votes).to_owned());
        }
        Ok(first)
    }
    fn decode(&self, clip: &[f32], tokens: &[&[u8]], adapter: Option<&Adapter>) -> Result<String> {
        let mel = Tensor::from_vec(super::audio::mel(clip), (3000, 80), self.positions.device())?
            .to_dtype(self.positions.dtype())?;
        let mut x = (conv(&conv(&mel, &self.conv1, 1)?, &self.conv2, 2)? + &self.positions)?;
        for block in &self.encoder {
            x = block.forward(&x, None)?;
        }
        let encoded = self.post.forward(&x)?;
        let mut caches = self
            .decoder
            .iter()
            .map(|b| {
                Ok(Cache {
                    history: None,
                    audio: b.cross.as_ref().unwrap().project(&encoded)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let mut token = 50257;
        let mut bytes = vec![];
        let mut silence = 0.;
        let mut score = 0.;
        let mut count = 0;
        const EOT: usize = 50256;
        const SUPPRESS: &[usize] = include!("suppress.rs");
        for pos in 0..=215.min(24 + clip.len() / 2000) {
            let mut x = (match &self.embedding {
                QMatMul::Tensor(w) => w.narrow(0, token, 1)?,
                w => w.embedding(&Tensor::new(&[token as u32], self.positions.device())?)?,
            } + self.text_positions.narrow(0, pos, 1)?)?;
            for (b, c) in self.decoder.iter().zip(&mut caches) {
                x = b.forward(&x, Some(c))?;
            }
            x = x.apply(&self.norm)?;
            if let Some(a) = adapter {
                x = a.apply(&x)?;
            }
            let logits = x.apply(&self.embedding)?.to_dtype(DType::F32)?;
            if pos == 0 {
                silence = ops::softmax_last_dim(&logits)?.to_vec2::<f32>()?[0][50361];
                token = 50362; // English, no timestamps
                continue;
            }
            let mut l = logits.squeeze(0)?.to_vec1::<f32>()?;
            l.truncate(EOT + 1);
            for &id in SUPPRESS {
                l[id] = f32::NEG_INFINITY;
            }
            if pos == 1 {
                l[220] = f32::NEG_INFINITY;
                l[EOT] = f32::NEG_INFINITY;
            }
            token = (0..l.len())
                .reduce(|a, b| if l[a] >= l[b] { a } else { b })
                .unwrap();
            if !l[token].is_finite() {
                candle_core::bail!("non-finite decoder output")
            }
            score -= l.iter().map(|v| (v - l[token]).exp()).sum::<f32>().ln();
            if token == EOT {
                break;
            }
            bytes.extend_from_slice(tokens[token]);
            count += 1;
        }
        Ok(if silence >= 0.8 && score / (count + 1) as f32 <= -0.6 {
            String::new()
        } else {
            String::from_utf8_lossy(&bytes).trim().to_owned()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn q8_preserves_projection_and_tied_embedding_shape() {
        let cpu = &Device::Cpu;
        let weight = Tensor::ones((32, 64), DType::F32, cpu).unwrap();
        let layer = Projection::new(Linear::new(weight, None), true).unwrap();
        for n in [1, 4] {
            let input = Tensor::ones((n, 64), DType::F32, cpu).unwrap();
            let result = layer.forward(&input).unwrap();
            assert_eq!(result.dims(), [n, 32]);
            assert!((result.to_vec2::<f32>().unwrap()[0][0] - 64.).abs() < 0.1);
        }
        let row = layer
            .weight
            .embedding(&Tensor::new(&[3u32], cpu).unwrap())
            .unwrap();
        assert_eq!(row.dims(), [1, 64]);
    }
    #[test]
    fn adapter_is_a_normalized_residual() {
        let cpu = &Device::Cpu;
        let h = Tensor::new(&[[1f32, 3.]], cpu).unwrap();
        let adapter = Adapter {
            norm: LayerNorm::new(
                Tensor::ones(2, DType::F32, cpu).unwrap(),
                Tensor::zeros(2, DType::F32, cpu).unwrap(),
                1e-5,
            ),
            a: Tensor::new(&[[0f32, 1.]], cpu).unwrap(),
            b: Tensor::new(&[[1f32], [0.]], cpu).unwrap(),
            strength: 0.6,
        };
        let result = adapter.apply(&h).unwrap().to_vec2::<f32>().unwrap();
        assert!((result[0][0] - 1.5048).abs() < 0.0001);
        assert_eq!(result[0][1], 3.);
    }
}
