//! mmdet `ChannelMapper` for Grounding DINO: a 1×1 convolution and GroupNorm
//! per backbone level, then one stride-2 3×3 convolution on the last backbone
//! level for a fourth level. 256 channels, 32 groups, no activation.

use burn::module::Module;
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::{GroupNorm, GroupNormConfig, PaddingConfig2d};
use burn::tensor::{Device, Tensor};

const GROUPS: usize = 32;

/// mmcv `ConvModule` with GroupNorm: `conv` then `gn`.
#[derive(Module, Debug)]
pub struct ConvGn {
    conv: Conv2d,
    gn: GroupNorm,
}

impl ConvGn {
    fn new(config: Conv2dConfig, out: usize, device: &Device) -> Self {
        Self { conv: config.init(device), gn: GroupNormConfig::new(GROUPS, out).init(device) }
    }

    pub fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        self.gn.forward(self.conv.forward(x))
    }
}

#[derive(Module, Debug)]
pub struct ChannelMapper {
    convs: Vec<ConvGn>,
    extra_convs: Vec<ConvGn>,
}

impl ChannelMapper {
    pub fn new(inputs: &[usize], out: usize, device: &Device) -> Self {
        let last = *inputs.last().expect("at least one level");
        Self {
            convs: inputs
                .iter()
                .map(|&c| ConvGn::new(Conv2dConfig::new([c, out], [1, 1]), out, device))
                .collect(),
            extra_convs: vec![ConvGn::new(
                Conv2dConfig::new([last, out], [3, 3])
                    .with_stride([2, 2])
                    .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1)),
                out,
                device,
            )],
        }
    }

    pub fn forward(&self, feats: Vec<Tensor<4>>) -> Vec<Tensor<4>> {
        let last = feats.last().expect("at least one level").clone();
        let mut outs: Vec<Tensor<4>> =
            self.convs.iter().zip(feats).map(|(conv, x)| conv.forward(x)).collect();
        outs.push(self.extra_convs[0].forward(last));
        outs
    }
}
