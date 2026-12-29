# Flowers102 image classifier

A PyTorch convolutional network for classifying photographs into 102 flower categories. [FlowerNN.py](FlowerNN.py) defines four convolutional layers and a fully connected classifier. The repository includes trained weights and the original [training plot](plot.png).

## Evaluate the included model

From the repository root, create a Python environment with compatible PyTorch and torchvision releases.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch torchvision scipy scikit-learn matplotlib
```

Set `directory` in [runTrainedModel.py](runTrainedModel.py) to a writable dataset location such as `"./data"`. Run `python runTrainedModel.py`. The script downloads the torchvision Flowers102 test split, loads `./trained_model.pt` and reports test loss and accuracy.

The script selects CUDA when available and otherwise uses the CPU. If a CPU machine cannot load GPU weights, pass `map_location=device` to `torch.load`. Only load checkpoints you trust.

## Train from scratch

Set the same `directory` in [training.py](training.py) and run `python training.py`. The script loads the train, validation and test splits and sets the epoch count to 501. It writes `plot.png` in the working directory. Save a copy first to preserve the original plot.

**Checkpoint saving is commented out.** Enable the `torch.save` call with a new filename if you want to keep the new weights.

The original University of York GPU runs used virtual environments under `/scratch/student/<username>/` on csgpu1 or `/tmp/<username>/` on csgpu6 to stay within home directory quotas. Copy results to persistent storage before leaving a temporary environment.
