# Cine-generated enhancement with conditional diffusion

This repository provides PyTorch code for training and inference with a conditional diffusion model for cine-generated enhancement (CGE) in cardiac MRI.

For each slice, the model uses a 20-frame cine sequence, a reference frame and a blood pool contrast class to generate one CGE image. The implementation includes a cine encoder, a five-level denoiser, training losses and a DDIM sampler.

This implementation is intended for research.

## Setup

Python 3.10, PyTorch 2.4.0 and torchvision 0.19.0 were used for development. A CUDA GPU is recommended for the full network. CPU unit tests can run without a GPU or downloaded weights.

```bash
conda env create -f environment.yaml
conda activate cge-diffusion
python -m unittest discover -s tests -v
```

Full training uses a frozen ImageNet VGG16 feature extractor. Torchvision requests its standard weights on first use. On an offline system, provision the matching VGG16 weights in the Torch Hub cache in advance. Inference has no VGG dependency at runtime. Use trusted checkpoints only.

## Tensor contract

Supply one NumPy NPZ bundle per command. Arrays share the same batch dimension and order. Images are finite float32 values in [-1, 1]. The two commands accept different fields. The caller supplies every condition, including the reference frame and class. Use consistent class meanings throughout training and inference.

| Key | Shape | Type | Required by |
| --- | --- | --- | --- |
| `cine_images` | [B, 1, 20, 128, 128] | float32 | Both |
| `closest_cine_image` | [B, 1, 128, 128] | float32 | Both |
| `blood_pool_contrast_class` | [B] | int64, 0 through 4 | Both |
| `psir_image` | [B, 1, 128, 128] | float32 | Training |
| `image_location_mask` | [B, 128, 128] | bool | Optional during training |

The mask applies to mutual information. Omission includes the entire field. Inference accepts only the first three arrays. Unknown keys, nonfinite images, invalid labels and object arrays are rejected. The command line loads one complete bundle into host memory per process. For in-memory use, pass an equivalent dictionary of torch tensors through `tensor_io.validate_tensors`, then call `diffusion.training.training_loss` or `diffusion.ddim.sample_ddim` on the model device.

## Try the full pipeline

Run these commands from the repository root with an unused output directory. The generated arrays are random noise. They test shapes, optimization, checkpoint loading and sampling. The two training updates below cannot produce a meaningful research model.

```bash
python examples/synthetic_input.py --output runs/demo --count 1
python train.py --input runs/demo/training.npz --output runs/demo/weights --steps 1 --batch-size 1
python train.py --input runs/demo/training.npz --output runs/demo/weights --steps 2 --batch-size 1 \
  --resume runs/demo/weights/step_00000001.pt
python inference.py --input runs/demo/conditions.npz --checkpoint runs/demo/weights/step_00000002.pt \
  --output runs/demo/generated.npy --steps 2
```

The CLI saves a float32 NPY array of shape [B, 1, 128, 128] in [0, 1]. The Python sampler returns images on the model scale before conversion. Use a fresh filename for each output.

## Training on prepared arrays

```bash
python train.py --input train.npz --output runs/experiment --steps 10000 --save-every 1000
```

`--steps` is the total update target, including any completed updates. Choose it for your experiment. The command above illustrates the interface. The default batch size is 12 per process. Lower `--batch-size` to fit available memory. For multi-GPU training launch one process per device, for example with `torchrun --standalone --nproc-per-node=2 train.py --input train.npz --output runs/distributed --batch-size 1 --steps 100`. The last distributed batch may repeat a sample to equalize rank lengths.

Snapshots contain model and Adam states, completed updates, training settings, loss normalizers per process and the gradient scaler state. Resume with the original input in the same order, configuration, seed, batch size and number of workers. The loader checks the sample count and settings. It cannot detect a changed input of equal length. Checkpoints are saved at the requested interval and final step using hard links on a filesystem that supports them. Existing files are preserved.

## Inference

```bash
python inference.py --input conditions.npz --checkpoint model.pt --output generated.npy --seed 1234
```

The default sampler uses 100 deterministic DDIM steps with eta zero, from timestep 990 down to zero at intervals of ten. Each clean prediction is clipped to [-1, 1]. The initial Gaussian draw depends on the seed. Keep the device, batch size and software environment fixed when comparing outputs. Step counts must divide 1000 evenly.

Use a model state dictionary or a training snapshot from this implementation. A tensor-only sequence with the state dictionary first is also supported. A uniform `module.` prefix is removed before strict loading. The loader keeps `weights_only=True`. Export a plain model state dictionary in the trusted training environment if legacy optimizer objects prevent restricted loading.

## Method and configuration

- `configs/model.yaml` defines both CLIs' architecture and linear schedule of 1000 betas from 0.0001 to 0.02. The 53,467,471-parameter model uses widths 64 and 32 for denoising and cine encoding, respectively. Both use multipliers [1, 2, 2, 4, 4] with attention at 16 and 8 pixels.
- The encoder aggregates time with bidirectional higher-order convolutional recurrence. The denoiser receives the noisy image and reference frame as two channels, together with time and class embeddings and five cine feature maps.
- `configs/training.yaml` defines Adam, gradient clipping at 1, Min-SNR weighting with gamma 5, and a 5000-step warmup followed by cosine decay. The first update uses the base learning rate of 0.00002. The schedule sets the rate after each update.
- Training combines noise MSE, reconstructed-image L1, negative normalized Gaussian mutual information and frozen VGG16 feature and style losses with weights 100, 100, 10 and 20. The zero-based VGG feature block is 5 and the style blocks are 1 and 2. Each term initially uses its detached reciprocal magnitude. At update 50 the normalizer switches to running scales with momentum 0.98. The total can appear constant early on. Inspect the individual terms and gradient norm.
- `configs/inference.yaml` controls the sampling defaults. The synthetic example overrides the 100-step default with `--steps 2` for a quick check.

See [LICENSE](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md).
