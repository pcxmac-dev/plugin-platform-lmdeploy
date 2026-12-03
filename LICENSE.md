# Licence

What you may do with this repository's code, and what the parts of it that are not Liminal's ask of you.

## This repository's code

Everything in this repository that Liminal's authors wrote (its code, tests, test data and documents: all of it but
what the next section names) is under the BSD Zero Clause License (0BSD, SPDX `0BSD`). Its full text is in
[LICENSE](LICENSE). In short: you may use, copy, change and pass it on for any purpose, with or without a fee, with no
conditions at all, not even keeping a notice. It comes with no warranty of any kind.

The copyright holder may release future versions under a stricter licence. Every version already released stays under
0BSD for good: what you have under 0BSD, you keep under 0BSD. Contributions from outside are accepted only under 0BSD,
on terms that keep that freedom for the holder.

## Third-party parts in this repository

None. The files in `tests/data` are written for the tests from LMDeploy's and the Hugging Face Hub's own documents (not
recorded from a run). They name models and their licences (one names Llama 3.2's) as metadata only: no model is in this
repository. They are Liminal's, under 0BSD.

The plugin names its icon (`lmdeploy`, LMDeploy's mark); the drawing is in liminal-libs' `icons.js`, not here, and
liminal-libs' LICENSE.md says what applies to makers' marks drawn as icons (each maker's trademark rules: a mark names
the product and implies no endorsement).

## Dependencies (installed, not included)

What pip installs with this package. None of it is in this repository.

- **liminal-libs** (`>=1.99.0`, pcxmac-dev/liminal-libs): Liminal's own library, under 0BSD (decision D21). Its own
  dependencies and their licences are listed in its LICENSE.md.

For the tests only (the `dev` extra, never installed with the plugin): pytest (MIT). The CI workflow
(`.github/workflows/ci.yml`) runs on GitHub with GitHub's `actions/checkout` and `actions/setup-python` (both MIT):
build-time only, never shipped.

All of these are notice-only at most: whoever redistributes one of them keeps its licence and copyright notices with it.
None asks more than that.

## Software and services it drives

- **LMDeploy 0.18.0** (Apache-2.0, as its README states; PyPI's licence field is empty): installed on your click into a
  uv environment of the plugin's own and run as `lmdeploy serve`.
- **What LMDeploy brings**, each under its own terms, none of them accepted for you: PyTorch 2.11.0 and torchvision
  0.26.0 for CUDA 12.8 (BSD-3-Clause, with the licences of what their wheels hold), NVIDIA's CUDA libraries (NVIDIA's
  proprietary terms), Ray (Apache-2.0), Hugging Face's libraries (Apache-2.0), uv 0.13.8 (MIT or Apache-2.0) and its
  CPython 3.12.16 (the PSF's licence). The rest of the environment, as uv resolves it from PyPI and PyTorch's index on
  the day: UNKNOWN (to check).
- **nvidia-smi** (part of NVIDIA's driver, proprietary): run to read the GPU.
- **The Hugging Face Hub's API and its `hf` downloader**: asked on your click; with your Hugging Face token when you
  keep one in the Liminal login, and then your Hugging Face account's terms apply to those calls. Hugging Face's terms:
  not read here, to confirm.

None of this is in this repository or shipped by Liminal. You install each program (or the plugin installs it on your
click, from its maker's own servers) and you accept its licence or terms yourself. Liminal runs it as a separate program
and talks to it over its command line, its API or its files, so its licence places no condition on Liminal's code.
Conditions would apply only to whoever passes that software itself on to others, for example in an installer or a disk
image.

## Data terms

- **Model weights.** No model is in this repository and none is downloaded by itself. Each model carries its own
  licence, and many are use-restricted: for example the Llama Community License and Gemma's Terms of Use come with
  acceptable-use policies (Llama's also asks for attribution, "Built with Llama", and sets a limit on monthly active
  users), while others, such as Qwen3, are Apache-2.0. You accept a model's licence yourself, one model at a time,
  before it is downloaded (the plugin refuses a download until `accept_licence` is given). Whoever downloads, uses or
  passes on a model is bound by that model's licence, whatever Liminal's own licence says. The model field's example is
  `Qwen/Qwen3-0.6B` (Apache-2.0). With your Hugging Face token, a gated, use-restricted repository (such as Meta's Llama
  or Google's Gemma) can be downloaded once your Hugging Face account has accepted its terms on huggingface.co: that
  acceptance is yours.

- **Model metadata** from the Hugging Face Hub (names, files, sizes, licence names): kept in memory for an hour, never
  stored or passed on. Hugging Face's terms: to confirm.

Liminal's master licence summary: https://github.com/pcxmac-dev/liminal/blob/main/LICENSES.md
