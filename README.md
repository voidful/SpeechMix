# SpeechMix

Explore different way to mix speech model(wav2vec2, hubert) and nlp model(BART,T5,GPT) together.   

Implementation of:   
[Large-Scale Self- and Semi-Supervised Learning for Speech Translation](https://arxiv.org/abs/2104.06678) - ACL2021   
[Multilingual Speech Translation with Efficient Finetuning of Pretrained Models](https://arxiv.org/abs/2010.12829) - ACL2021   
[Lightweight Adapter Tuning for Multilingual Speech Translation](https://arxiv.org/abs/2106.01463) - Interspeech 2021   
[Improving Speech Translation by Understanding and Learning from the Auxiliary Text Translation Task](https://arxiv.org/abs/2107.05782) - ACL2021   
[A General Multi-Task Learning Framework to Leverage Text Data for Speech to Text Tasks](https://arxiv.org/abs/2010.11338) - ICASSP 2021   

[Examples](example) · [Python package](setup.py) · [Dependencies](requirements.txt) · [Tests](test)

## Installation

### pip install

```bash
pip install speechmix
```

### Build from source

git clone and cd into this project.

```shell
pip install -e .
```

## Try a pair of recordings offline

From the repository root, decode the two eSpeak examples and preview the split.
Only the audio dependencies are needed for this check.

```bash
python -m pip install numpy scipy soundfile
python speechmix/module/local_data.py example/pairs.csv
```

Expect two usable pairs, one training item, one validation item and zero
overlapping paths. These short synthetic clips exercise the input pipeline.
They are too small to evaluate a speech model.

For your own data, create a UTF-8 CSV like [example/pairs.csv](example/pairs.csv).

```csv
path,text
audio/001.wav,"A short sentence, with a pause."
audio/002.flac,The next sentence.
```

Paths are resolved relative to the CSV first. Absolute paths and existing
working-directory paths also work. Audio is mixed to mono at 16 kHz.
By default, only clips strictly between 1 and 20 seconds are retained.
The preview lists excluded recordings with their CSV line, filename and
duration on stderr. It also warns if every sample after mono conversion
is zero. Silence alone does not discard a recording. Check the transcript
and listen to the clip before using it for training.
The checker previews one recording, but training requires two distinct
usable paths at minimum. Ten percent of paths (rounded up) are held out
using seed 42. Repeated paths stay together. Remove duplicate recordings
with different filenames and plan speaker splits separately.

### Train on local files

Install the full project first. This command needs the speech and language
model weights. Use your own corpus in place of `my-pairs.csv`.

```bash
python speechmix/module/local_data.py my-pairs.csv --seed 42
python train.py --custom_set my-pairs.csv --seed 42 --num_proc 1 \
  --speech_model_config wav2vec2 --nlp_model_config facebook/bart-base \
  --SpeechMixEED --batch 2 --epoch 1 --lr 4e-5
```

The local split cache is opt-in with `--cache`. It contains paths, audio
features and transcripts under `.cache/`. Do not share it with private data.
Set `WANDB_PROJECT` only when using `--wandb`.

## base
```shell
python train.py --speech_model_config wav2vec2 \
--nlp_model_config facebook/bart-base \
--SpeechMixEED \
--dataset librispeech_asr \
--field clean \
--train_split train.100 \
--test_split validation \
--batch 3 \
--grad_accum 20 \
--epoch 30 \
--worker 15 \
--share_layer_ratio 0 \
--down_scale 2 \
--lr 4e-5 \
--warmup_steps 500 \
--wandb \
--notes base
```


