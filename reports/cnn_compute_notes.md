# CNN compute problem — notes and options

You mentioned the team is stuck on compute for the CNN/image work but hasn't pinned down the exact cause yet. This is almost always one of three things, in order of how often it's actually the culprit for a student team:

1. **Loading full-size images (or all of them) into memory at once** — this is the #1 cause of "kernel died" / process killed / laptop freezing. Fix: stream from disk with a `Dataset` + `DataLoader` (see `src/dataset.py`), never a big numpy array built up front.
2. **No/limited GPU, or hitting free-tier limits** (Colab free tier disconnects/throttles after a while; Kaggle gives ~30h GPU/week). Fix: transfer learning (below) so you need far fewer epochs, and treat GPU time as a scarce resource you spend on final runs, not experimentation.
3. **Images too large for the GPU's VRAM** ("CUDA out of memory"). Fix: smaller image resolution, smaller batch size, mixed precision, gradient accumulation.

## What to check first

Run this and paste the output back if you want a specific diagnosis instead of guessing:

```python
import torch
print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU")
```

And note exactly what error/symptom you get (OOM error text, kernel restart, or just "it's slow" — these need different fixes).

## Concrete fixes, cheapest first

**1. Transfer learning instead of training from scratch.** Start from an ImageNet-pretrained ResNet/EfficientNet and fine-tune, rather than training a CNN from random weights. This is the single biggest lever — it cuts both training time and the amount of data you need to get a usable model, which matters for a clinical dataset that's probably not huge. Already wired up in `src/train_cnn.py`.

**2. Downsize images.** Full-resolution CT/MRI slices (512×512 or larger) are rarely necessary — 128×128 or 224×224 is standard for CNN classification and cuts memory use by 4–16x with little accuracy loss for most tasks. Controlled by `--image-size` in the training script.

**3. Smaller batch size + gradient accumulation.** If you're OOM-ing, drop `--batch-size` (e.g. to 8 or 16) and raise `--grad-accum-steps` to simulate a bigger effective batch without the memory cost.

**4. Mixed precision (AMP).** Roughly halves GPU memory and speeds up training on any recent NVIDIA GPU, for basically free accuracy-wise. Already on by default in `src/train_cnn.py` when a GPU is available.

**5. Subsample while prototyping.** Don't iterate on the full dataset. Use `--subsample 1000` (or whatever) to get the pipeline working end-to-end in minutes, then scale up for the real run once you're confident it works.

**6. Stream data, don't preload it.** `src/dataset.py` loads one image at a time via `Dataset.__getitem__`, with `DataLoader(num_workers=2)` prefetching in the background. If your current code does something like `images = [np.array(Image.open(p)) for p in all_paths]` before training starts, that's very likely your actual bottleneck.

## If none of that is enough: where to get more compute

- **Kaggle Notebooks**: free P100/T4 GPU, ~30 hours/week, no credit card needed — often more reliable than Colab free tier for a full training run.
- **Google Colab Pro** (~€10/month): longer sessions, better GPUs, fewer disconnects — worth it for a few weeks if the free tier keeps cutting you off mid-training.
- **Nova SBE / university compute**: worth asking Prof. Shen or IT whether the school has any GPU cluster or cloud credits (Azure/AWS academic credits) available for Field Lab projects — some programmes do and it's free.
- **Google Cloud / AWS / Azure free credits**: student or new-account credits (varies, usually $50-300) can cover a handful of full training runs if you set up a Colab-equivalent notebook there instead.

## Suggested order of operations for the team

1. Get the pipeline running end-to-end on a small subsample (few hundred images) on CPU or free Colab, just to prove the code works.
2. Apply fixes 1-4 above.
3. Only once that's solid, request a full run on Kaggle/Colab Pro with the full dataset.

Happy to adjust `src/train_cnn.py` and `src/dataset.py` once you tell me the actual image format/size and which error you're hitting — right now they're written to be a solid generic starting point, not tuned to your exact dataset.
