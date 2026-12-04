<h1 align="center">Compatible Multimodal Continual Learning<br>Across Model Upgrades</h1>

<p align="center">
    📃 <a href="https://arxiv.org/abs/2612.05233" target="_blank">Paper</a> | 🌐 <a href="https://cobe.marcogarosi.com/" target="_blank">Project page</a> | 🤗 <a href="https://huggingface.co/papers/2612.05233" target="_blank">Hugging Face Papers</a>
</p>

<h4 align="center"><a href="https://scholar.google.com/citations?user=BEIogS4AAAAJ">Marco&nbsp;Garosi</a><sup>1</sup>, <a href="https://scholar.google.com/citations?user=B7VHm9UAAAAJ">Niccolò&nbsp;Biondi</a><sup>1</sup>, <a href="https://scholar.google.com/citations?user=ykFtI-QAAAAJ">Tatiana&nbsp;Tommasi</a><sup>2</sup>, <a href="https://scholar.google.com/citations?user=bqTPA8kAAAAJ">Massimiliano&nbsp;Mancini</a><sup>1</sup>, and <a href="https://scholar.google.com/citations?user=xf1T870AAAAJ">Elisa&nbsp;Ricci</a><sup>1,3</sup></h4>

<p align="center"><sup>1</sup>University of Trento&nbsp;&nbsp;&nbsp;<sup>2</sup>Politecnico di Torino&nbsp;&nbsp;&nbsp;<sup>3</sup>Fondazione Bruno Kessler</p>

<p align="center"><a href="https://mhug.disi.unitn.it/"><img src="assets/mhug_logo.png" height="30" align="absmiddle" alt="MHUG logo"></a>&nbsp;<b><a href="https://mhug.disi.unitn.it/">MHUG</a>, University of Trento, Italy</b></p>

<p align="center">
  <img src="assets/teaser.png" width="70%" alt="The base model is replaced mid-stream without past task data; a compatible upgrade preserves learned skills, gains on unseen tasks and beats the new model alone">
</p>

<p align="center"><i>A continual learner should outlive its base model.</i></p>

Continual learning systems are built to last, but their base models are not. When a stronger multimodal LLM comes out, the skills a deployed system has learned are tied to the old one, and the original task data is usually gone. We replace the base model **in the middle of the continual-learning stream, without past task data**, and learning resumes on the new model.

✨ **Highlights**

(i) **Compatible replacement**, a definition of a successful upgrade: keep the skills learned so far, gain on unseen tasks over the old system, and beat the new model used alone. 🧭

(ii) **CoBe**, which writes a *task bequest* after every task, before forgetting sets in: web-retrieved images, generated questions and the model's answers, with no original training example stored. At replacement the new model trains on the bequests, with no need for the retired model or a shared architecture. 📜

(iii) **72 configurations** (three benchmarks, eight model upgrades, three CL methods): CoBe gives 38 compatible replacements, against at most 10 for the baselines, and beats the old system in 61. 📈

## 📢 About this code

This repository contains the code for one setting of the paper: the **UCIT** benchmark (with MMBench and MMStar for general abilities), the **SAME** continual-learning method, **LLaVA-1.5-7B replaced by Qwen2.5-VL-7B** after three tasks, and **CoBe**.

🚧 We are working on releasing the full, rewritten codebase. It is modular in every component (models, CL methods, transfer methods, benchmarks): each is a class registered by name and chosen in the experiment's YAML file, so new ones can be added without touching the rest.

## 🧬 Method

<p align="center">
  <img src="assets/method.png" width="100%" alt="CoBe: visual retrieval, question generation and pseudo-labelling build a bequest after each task; at replacement the new model trains on all bequests">
</p>

After every task, CoBe builds its bequest in three steps. (1) **Visual retrieval**: images close to the task's training images are retrieved from a public pool, near-duplicates dropped. (2) **Question generation**: a LoRA on the old model, trained on the task's questions only, writes a question for each retrieved image. (3) **Pseudo-labelling**: the old model, right after learning the task, answers them, and only confident, valid answers are kept. At replacement, the new model trains on the union of the bequests, then continues the sequence.

## 🛠️ Installation

Requires [uv](https://docs.astral.sh/uv/) (it installs Python 3.12 if needed) and a machine with two GPUs.

```bash
git clone https://github.com/marco-garosi/CoBe.git && cd CoBe
uv sync --extra cu126 --extra all    # PyTorch for CUDA 12.6 (--extra cu130 for CUDA 13.0)
source .venv/bin/activate
export COBE_DATA=/path/to/data COBE_POOLS=/path/to/pools
```

The commands below run in this environment (`uv run` would reinstall it without the extras). The two variables name folders of your choice, empty at first:

- `COBE_DATA` holds the benchmarks: `ucit/` (with `instructions/` and `images/`), `mmbench/`, `mmstar/`, and `hub/` (the files downloaded for the last two).
- `COBE_POOLS` holds the image collections CoBe retrieves from: `cc12m/`, `cosyn-400k/`, `wit/`.

## 📦 Data

### Benchmarks

UCIT is downloaded as its authors describe in [HiDe-LLaVA](https://github.com/Ghy0501/HiDe-LLaVA). The instruction files come from [`HaiyangGuo/UCIT`](https://huggingface.co/datasets/HaiyangGuo/UCIT) on Hugging Face Hub (the `UCIT/` folder, revision `c28c148`; the CLEVR files are in `CLEVR-Math/` and the VizWiz files in `VizWiz.zip`). The images come from each dataset's own source:

| Images | Source |
|---|---|
| ArxivQA | [`MMInstruction/ArxivQA`](https://huggingface.co/datasets/MMInstruction/ArxivQA) on Hugging Face Hub |
| ImageNet-R | [`HaiyangGuo/UCIT`](https://huggingface.co/datasets/HaiyangGuo/UCIT) on Hugging Face Hub |
| IconQA | the [IconQA](https://iconqa.github.io/) site |
| CLEVR-Math | [`dali-does/clevr-math`](https://huggingface.co/datasets/dali-does/clevr-math) on Hugging Face Hub |
| VizWiz | the [VizWiz](https://vizwiz.org/tasks-and-datasets/image-captioning/) image-captioning page |
| Flickr30k | [`HaiyangGuo/UCIT`](https://huggingface.co/datasets/HaiyangGuo/UCIT) on Hugging Face Hub |

Organise them under `$COBE_DATA/ucit` in the authors' layout:

```
ucit/
|-- images/
|   |-- ArxivQA/images/
|   |-- CLEVR/images/{train,val}/
|   |-- Flickr30k/{train,val}/
|   |-- IconQA/iconqa_data/iconqa/
|   |-- ImageNet-R/{train,test}/
|   `-- VizWiz/{train,val}/
`-- instructions/
    |-- ArxivQA/{train_4w.json,test_3000.json}
    |-- CLEVR/{train_4w.json,test_3000.json}
    |-- Flickr30k/{train_brief_4w.json,test_3000.json,val_coco_type_3000.json}
    |-- IconQA/{train.json,test_3000.json}
    |-- ImageNet-R/{train.json,test_3000.json}
    `-- VizWiz/{train.json,test_3000.json,val_coco_type_3000.json}
```

MMBench and MMStar (MathVista is read only to find which dataset each MMStar question comes from):

```bash
hf download HuggingFaceM4/MMBench data/validation-00000-of-00001-93861598ee8837c0.parquet --repo-type dataset --revision 215b79e126bea0777a489683f239edd0a6012a8a --local-dir $COBE_DATA/hub
hf download Lin-Chen/MMStar mmstar.parquet --repo-type dataset --local-dir $COBE_DATA/hub
hf download AI4Math/MathVista data/testmini-00000-of-00001-725687bf7a18d64b.parquet --repo-type dataset --local-dir $COBE_DATA/hub
MMBENCH=$COBE_DATA/hub/data/validation-00000-of-00001-93861598ee8837c0.parquet
python -m cobe.benchmarks.mmbench.prepare --parquet $MMBENCH --out $COBE_DATA/mmbench
python -m cobe.benchmarks.mmstar.prepare --mmstar $COBE_DATA/hub/mmstar.parquet --mmbench $MMBENCH \
    --mathvista $COBE_DATA/hub/data/testmini-00000-of-00001-725687bf7a18d64b.parquet --out $COBE_DATA/mmstar
```

The models (LLaVA-1.5-7B, Qwen2.5-VL-7B, DINOv2-L, CLIP ViT-L/14-336) are downloaded from Hugging Face Hub when first used; on a machine without internet, `$COBE_CHECKPOINTS` maps their names to local copies.

### Image pools

CoBe retrieves its images from three public collections. Only the images are used. Each collection goes in a folder of `$COBE_POOLS`, as webdataset shards in the layout [`img2dataset`](https://github.com/rom1504/img2dataset) writes: `00000.tar`, `00001.tar`, ... hold the images `<key>.jpg` (nine digits, 10,000 keys per shard).

| Folder | Collection | First key |
|---|---|---|
| `cc12m` | [Conceptual 12M](https://github.com/google-research-datasets/conceptual-12m), downloaded with `img2dataset` at 256 px (about 10.3 M images) | 0 |
| `cosyn-400k` | CoSyn-400K, [`allenai/CoSyn-400K`](https://huggingface.co/datasets/allenai/CoSyn-400K) on Hugging Face Hub (0.4 M images) | 100,000,000 |
| `wit` | [WIT](https://github.com/google-research-datasets/wit), the Wikipedia image-text dataset, at 300 px (about 6.5 M images) | 200,000,000 |

Every pool image is embedded once with DINOv2-L (GPU-hours for the larger pools):

```bash
EXP=configs/experiments/ucit/same/llava-1.5-7b_to_qwen2.5-vl-7b_cobe.yaml
cobe run $EXP -t 'cobe.pool_embed[cc12m]' -t 'cobe.pool_embed[cosyn-400k]' -t 'cobe.pool_embed[wit]'
```

The embeddings are kept in the stage cache (`cache/`, or `$COBE_CACHE`) and reused. The tasks' own training images are embedded by the experiment itself.

## 🚀 Run

```bash
cobe plan $EXP    # the steps the run will take, and which are already done
cobe run  $EXP    # on this machine's GPUs, one step at a time
cobe ls           # the finished runs
cobe show results/<experiment>/<config hash>/runs/<run>
```

On a cluster, call `cobe run` from your own job script. A run that stops, for example at a time limit, continues from where it stopped when the same command is given again. Scoring the captions of VizWiz and Flickr30k needs Java.

LLaVA-1.5-7B learns the first three UCIT tasks with SAME and writes a bequest after each. Qwen2.5-VL-7B then trains on the bequests and learns the last three tasks. Every state is evaluated on the UCIT tasks, MMBench and MMStar. `cobe show` prints the score matrix (one row per state, one column per task), the final average, BWT, and the MMBench and MMStar scores (on the questions that share no source dataset with UCIT, with the full-set score beside them).

## 🙏 Acknowledgements

Parts of this code are adapted from [PRISM](https://github.com/LAMDA-CL/Prism) (the SAME implementation, the UCIT reader and scorers) and [LLaVA](https://github.com/haotian-liu/LLaVA). UCIT comes from [HiDe-LLaVA](https://github.com/Ghy0501/HiDe-LLaVA). We thank their authors for releasing them.

## 📄 License

The code is released under the [MIT License](LICENSE). The parts adapted from other projects keep their licences, listed in [NOTICE](NOTICE). Datasets, image pools and model weights are subject to their own licences and terms of use.

## 📝 Citation

If you find this work useful, please consider giving a star ⭐ and citing it:

```bibtex
@article{garosi2026cobe,
  title   = {Compatible Multimodal Continual Learning Across Model Upgrades},
  author  = {Garosi, Marco and Biondi, Niccol{\`o} and Tommasi, Tatiana and Mancini, Massimiliano and Ricci, Elisa},
  journal = {arXiv preprint arXiv:2612.05233},
  year    = {2026}
}
```
