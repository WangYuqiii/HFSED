# Model-weight and third-party notices

The repository's MIT `LICENSE` covers the original HFSED source code and
documentation, **not** third-party datasets, models, or their weights.

The HFSED LoRA/SSAM adapters in `checkpoints/` must be used with the Stable
Diffusion v1.5 backbone. That backbone is not redistributed here. Its model
card identifies the [CreativeML OpenRAIL-M license](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5),
and users must review and comply with the applicable upstream model terms.
The MIT license for our code does not replace those terms.

The separate DenSeCPN checkpoint is supplied as a GitHub Release artifact to
support reproduction of the paper's training guidance and detector-dependent
evaluation. Raw SAR datasets and third-party baseline weights are not
redistributed; obtain them from their respective providers under their own
terms.
