# TF Demucs Instrument Separation

A TensorFlow/Keras implementation of Hybrid Demucs for music source separation. The model combines waveform and spectrogram processing with cross-attention to estimate 13 instrument stems from a mixed recording. The repository includes a saved Keras model and notebooks for training, evaluation, and inference.

## Quick start

From the repository root, install the notebook dependencies and launch Jupyter:

```sh
python -m pip install tensorflow numpy librosa soundfile notebook
python -m notebook
```

1. Open [prediction.ipynb](prediction.ipynb). In the model-loading cell, change the checkpoint path to `demucs_v4_fixed_model (2).keras` to match the filename in this repository.
2. In the final cell, set `AUDIO_PATH` to your input WAV file and `OUTPUT_DIR` to the folder where you want the stems saved. Adjust `BATCH_SIZE` to suit available memory.
3. Run the cells in order. The notebook converts stereo inputs to mono, resamples to 44.1 kHz when needed, and processes overlapping chunks in batches. It uses a Hann window and 50% overlap to reconstruct full-length, 16-bit WAV stems.

**Known issue.** The saved prediction run ends with `KeyError: 'conv1d_155'`. If you encounter the same error, inspect the output returned by the loaded model and align the notebook’s output-key mapping with the checkpoint before exporting stems. Verify the stem order before assigning instrument labels.

## Instrument stems

Guitar, drums, piano, bass, strings (continued), organ, synth lead, synth pad, chromatic percussion, brass, pipe, reed, and strings.

## Training and evaluation

| File | Purpose |
| --- | --- |
| [demucs_v4_model.py](demucs_v4_model.py) | Defines the model architecture, custom Keras layers, and waveform reconstruction loss. |
| [Training.ipynb](Training.ipynb) | Trains on pre-chunked Slakh2100 mixtures and reference stems. The notebook uses TensorFlow’s `MirroredStrategy` and mixed bfloat16 precision. Set `DATA_ROOT` to your local training split and review the batch and checkpoint settings before running. |
| [Testing.ipynb](Testing.ipynb) | Loads a saved model and reports per-instrument loss. Set `test_dir` to your local pre-chunked test split, update the checkpoint path, and review `TEST_STEPS`. |
| [prediction.ipynb](prediction.ipynb) | Runs the saved model on a mixed recording and exports estimated stems. |

The model’s default input is a 10-second mono waveform at 44.1 kHz (441,000 samples). Training and evaluation require local copies of the prepared Slakh2100 splits.
