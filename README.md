# Cine-generated enhancement with conditional diffusion

This repository provides a PyTorch implementation of a conditional diffusion model for cine-generated enhancement (CGE) in cardiac MRI. Given a 20-frame cine sequence, a reference frame and a blood pool contrast class, the model generates one CGE image per slice.

## Preliminary implementation

For a reproducible code reference, use the [versioned source (v0.1.0-pre.1)](https://github.com/Flexibility06/Cine-Generated-Enhancement-Diffusion/tree/v0.1.0-pre.1). The [preliminary branch](https://github.com/Flexibility06/Cine-Generated-Enhancement-Diffusion/tree/release/preliminary) contains training and inference scripts, the model, configuration files and tests.

- [Read the setup instructions and tensor requirements](https://github.com/Flexibility06/Cine-Generated-Enhancement-Diffusion/blob/v0.1.0-pre.1/README.md)
- [Download the source ZIP](https://github.com/Flexibility06/Cine-Generated-Enhancement-Diffusion/archive/refs/tags/v0.1.0-pre.1.zip)
- [View third-party notices](https://github.com/Flexibility06/Cine-Generated-Enhancement-Diffusion/blob/v0.1.0-pre.1/THIRD_PARTY_NOTICES.md)

The example uses synthetic inputs to demonstrate training, checkpoint loading and inference. This implementation is intended for research.
