# Frozen and Fine-Tuned ResNet-18 Features for Pet Breed Classification

## Environment

I ran the experiments in a Conda environment named `AIP201` with Python 3.11.16, PyTorch 2.5.1+cu121, NumPy 2.4.3 and Pillow 12.1.1.

- **Inference** runs on CPU. The notebook was tested on Windows with the AIP201 kernel (ipykernel 7.3.0). No GPU, network access or dataset download is needed.
- **Training** used one NVIDIA GeForce RTX 3090 with CUDA 12.1. The full run settings are in `results/protocol.json`.
- **Figures** use Matplotlib. It is only needed to regenerate the plots.

## Checkpoint and input image paths

| File | Path relative to `code/` |
| --- | --- |
| Model checkpoint (Frozen ResNet-18, seed 201, epoch 19) | `checkpoints/frozen_201.pt` |
| Input image | `samples/Abyssinian_201.jpeg` |

Both files are included. The sample is the original Oxford-IIIT Pet test image `Abyssinian_201.jpg` with the extension changed to `.jpeg`. To use another JPEG or PNG, set the optional environment variable `CW2_PET_IMAGE` to its full path.

## Run inference script

Download all files from Github and open `code/inference.ipynb` in Jupyter. Select the AIP201 kernel and run all cells.

Alternatively, run this single command from the `code` directory in the AIP201 environment. It executes the same notebook cells in order.

```text
python -c "import json; nb=json.load(open('inference.ipynb',encoding='utf-8')); exec('\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code'))"
```

Expected output for the supplied image

```text
Image: Abyssinian_201.jpeg
Predicted breed: Abyssinian
Model confidence: 95.9%
```

Confidence is the highest softmax score among the 37 breeds for this image.

## Training files and results

- `training/train.py` runs Scratch, Frozen and full fine-tuning for seeds 201, 202 and 203. The nine selected checkpoints are in `checkpoints/`.
- `initial_weights/resnet18-f37072fd.pth` contains the ImageNet-1K V1 weights used to initialise the two transfer methods during training.
- `results/` contains the data split, epoch histories, test predictions, crop comparisons and summary statistics.
- `analysis/audit_review.csv` records the category and visual evidence for the 20 reviewed errors.
- `python analysis/figures.py` regenerates both report figures from the saved CSVs and produces `analysis/scratch.png`.
