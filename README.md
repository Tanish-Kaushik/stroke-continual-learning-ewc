🧠 Data-Efficient Continual Learning for Ischemic Stroke Assessment

<p align="center">
  <strong>Continual Learning · Self-Supervised Learning · Semi-Supervised Learning · Vision Foundation Models · PEFT/LoRA</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8%2B-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-1.12%2B-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Research-2024--2027-orange" alt="Research period">
  <img src="https://img.shields.io/badge/Status-Research%20prototype-blue" alt="Research prototype">
  <img src="https://img.shields.io/badge/License-MIT-green" alt="MIT License">
</p>

> **Research supervisor:** Professor Kavitha Muthu Subash, Nagasaki University  
> **Research theme:** Pattern Recognition and Understanding  
> **Research focus:** Reducing dependence on manually labelled medical images while investigating how models can learn from evolving medical imaging data.

---

## 📌 Project Overview

Deep-learning systems for medical image analysis face two connected challenges:

1. **Limited labelled data.** Medical images require expert interpretation, and creating reliable annotations is time-consuming. Hospitals and research teams may not have enough labelled scans to train a model from scratch.
2. **Knowledge retention during model updates.** A model trained on one dataset or imaging modality may lose previously acquired performance when it is updated with new data. This is commonly known as **catastrophic forgetting**.

This project investigates data-efficient approaches for ischemic-stroke-related image assessment. The work progressed through several research directions: continual-learning methods, replay-based methods, self-supervised contrastive learning, semi-supervised pseudo-labelling, and finally parameter-efficient adaptation of a pretrained vision foundation model.

The central experimental finding so far is that **adapting pretrained visual representations with DINOv2 and LoRA produced the strongest recorded data-efficiency results** among the approaches investigated.

This repository documents both successful and unsuccessful experiments. Failed experiments are retained because their analysis helped identify limitations in the original training strategy and motivated the move toward pretrained representations.

---

## 🎯 Research Objectives

- Develop image-classification workflows for stroke-related medical imaging.
- Investigate catastrophic forgetting when learning from sequential datasets.
- Reduce the amount of manually labelled data required for useful model performance.
- Evaluate continual, self-supervised, semi-supervised, and parameter-efficient learning strategies.
- Compare training from scratch with adaptation of pretrained visual representations.
- Keep experiments reproducible and report results obtained from real dataset runs rather than simulated values.
- Establish a research foundation that can later be extended to multi-modal and longitudinal clinical assessment.

---

## 🗂️ Datasets

The experiments have used two public research datasets. Their labels and roles are not identical, so results from the two datasets should not be treated as if they were one interchangeable classification benchmark.

### 1. Brain Stroke CT Image Dataset

- **Modality:** CT
- **Source:** [Kaggle – Brain Stroke CT Image Dataset](https://www.kaggle.com/datasets/afridirahman/brain-stroke-ct-image-dataset)
- **Reported project split:** 2,000 training images and 501 validation images.
- **Task labels used in the project:** `Stroke` and `Normal`.
- **Role:** Main CT image-classification dataset and the dataset used for the recorded label-fraction comparison.

The project pipeline reads the image files, converts them to grayscale, resizes them, normalises pixel values, and replicates the grayscale channel to create a three-channel input when required by an ImageNet-pretrained model.

**Important label clarification:** The CT classification task described in this repository is Stroke vs Normal. It should not be described as Ischemic vs Haemorrhagic unless a separately verified annotation protocol and corresponding experiment support that distinction.

### 2. ISLES 2022

- **Modality:** Multi-parametric MRI
- **Source:** [ISLES 2022 – Zenodo record 7960856](https://zenodo.org/records/7960856)
- **Data format:** 3D neuroimaging volumes, with 2D slices extracted for experiments where required.
- **Task labels used in the project pipeline:** Lesion vs No Lesion, derived from lesion-mask information.
- **Role:** MRI-side data for the progressive CT-to-MRI continual-learning investigation.

The MRI data are volumetric and require different preprocessing from ordinary 2D CT image files. The project pipeline uses NIfTI-compatible tooling to read volumes and lesion masks.

### Dataset and experiment scope

The progressive continual-learning experiments were framed as:

| Stage | Data | Purpose |
|---|---|---|
| Task 1 | Brain Stroke CT | Learn the initial CT classification task |
| Task 2 | CT data with ISLES 2022 MRI data | Investigate learning from additional MRI data while retaining earlier CT performance |

The later DINOv2 + LoRA label-efficiency comparison is reported separately as a CT classification experiment. The reported label-fraction numbers below should **not** be interpreted as a combined CT+MRI result.

---

## 🧪 Research Development and Methods

The project developed iteratively. Each method was implemented and evaluated to understand a different part of the problem.

### Phase 1 — Baseline and Continual Learning

**Baseline: Standard fine-tuning**

A ResNet-18 model pretrained on ImageNet was used as the initial convolutional baseline in the continual-learning experiments. The model was adapted to the project’s two-class classification tasks.

**Elastic Weight Consolidation (EWC)**

EWC estimates the importance of model parameters for a previously learned task using Fisher Information. It penalises large changes to parameters considered important, aiming to reduce forgetting when a new task is learned.

**Experience Replay**

Replay stores a limited set of examples from an earlier task and mixes them into training on a later task. The purpose is to remind the model of previously learned data while it adapts to new data.

**EWC + Replay**

This hybrid combines parameter-importance regularisation with replay examples. It was investigated to determine whether the two forms of protection could improve retention together.

**Gradient Episodic Memory (GEM)**

GEM uses gradients computed from stored episodic examples to constrain updates, aiming to avoid updates that increase loss on previous tasks. An EWC + GEM variant was also explored.

**Observed lesson:** Continual-learning constraints were not consistently better than the baseline. In some runs, restricting parameter updates or gradients appeared to limit useful transfer between the CT and MRI tasks. The behaviour was sensitive to the training setup and hyperparameters; therefore, no single early continual-learning result should be treated as a universal conclusion.

### Phase 2 — Generative Replay Investigation

**Diffusion Replay**

A diffusion-based replay direction was explored to generate examples resembling previously seen medical images, with the aim of reducing the need to store original data.

The experiments did not produce sufficiently useful synthetic medical images for reliable replay. The observed generation quality and training requirements made this approach unsuitable in the current experimental setup.

Synthetic samples are not treated as real patient data, and generated images must not be represented as clinically valid scans.

### Phase 3 — Self-Supervised Learning

**SimCLR**

SimCLR was investigated as a contrastive self-supervised learning method. It creates two augmented views of an image and learns representations by bringing the positive pair closer in the embedding space while separating other examples.

The recorded NT-Xent training loss plateaued around **2.90** in the experiment. The project analysis identified the small dataset and constrained batch size as possible limitations for learning robust contrastive representations in this setup.

### Phase 4 — Semi-Supervised Learning

**CLCP-MT — Contrastive Learning with Class-Adaptive Pseudo-Labeling**

A semi-supervised direction was implemented to make use of unlabelled images in addition to the labelled subset.

The intended workflow used a teacher/student-style process:
1. Train using the available labelled subset.
2. Use a teacher model to predict labels for unlabelled examples.
3. Select predictions according to a confidence threshold.
4. Use accepted pseudo-labels during student training.
5. Gradually adjust the pseudo-labelling threshold according to the training schedule.

The recorded experiment encountered a cold-start limitation: the initial model did not produce enough sufficiently confident pseudo-labels. The pseudo-label contribution remained very small, and the approach did not outperform the baseline in the reported setup.

### Phase 5 — Parameter-Efficient Fine-Tuning with DINOv2 and LoRA

This became the strongest recorded direction in the project.

#### Why DINOv2?

DINOv2 is a vision foundation model trained using self-supervised learning on a very large image collection. Rather than learning all visual features from a small stroke dataset, the project starts from pretrained representations that already encode general visual structures such as edges, shapes, and textures.

#### What is PEFT?

Parameter-Efficient Fine-Tuning (PEFT) adapts a large pretrained model while updating only a small subset of its parameters. This can reduce training cost and the risk of overfitting compared with updating every parameter.

#### What is LoRA?

Low-Rank Adaptation (LoRA) represents a weight update using two smaller trainable matrices:

\[
W_{\mathrm{adapted}} = W + BA
\]

Here, \(W\) is the frozen pretrained weight matrix, while \(A\) and \(B\) are low-rank trainable matrices. The exact placement and rank are determined by the implementation configuration.

In this project:
- DINOv2 provides pretrained visual representations.
- The foundation-model weights are frozen in the PEFT setup.
- LoRA adapters and the classification head are trained for the target classification task.
- The recorded implementation used the Hugging Face PEFT tooling and a DINOv2 backbone.
- The model input pipeline for this experiment used 224 × 224 images.

The project notes describe the trainable portion as approximately 1% of the model parameters. The exact trainable-parameter count should be taken from the run’s `print_trainable_parameters()` output when reproducing or publishing the experiment.

---

## 🏗️ Experimental Workflow

The overall workflow is summarised below.

```text
                  Public Medical Imaging Data
                             |
              +--------------+--------------+
              |                             |
        Brain Stroke CT                 ISLES 2022
          (2D images)                 (3D MRI volumes)
              |                             |
       Image preprocessing          Volume / mask processing
              |                             |
              +--------------+--------------+
                             |
                 Experimental learning paths
                             |
       +---------------------+----------------------+
       |                     |                      |
 Continual Learning     Self/Semi-Supervised    Foundation Model
 EWC, Replay, GEM,      SimCLR, CLCP-MT         DINOv2 + LoRA
 Diffusion Replay                                  |
       |                     |                      |
       +---------------------+----------------------+
                             |
                 Evaluation and comparison
                             |
         Accuracy · BWT · Loss · Data efficiency
                             |
             Error analysis and visualisation
```

### Main implementation components

| Component | Tools / methods |
|---|---|
| Programming language | Python |
| Deep-learning framework | PyTorch |
| Initial CNN backbone | ResNet-18 |
| Foundation model | DINOv2 |
| Parameter-efficient adaptation | LoRA / Hugging Face PEFT |
| Image processing | PIL, NumPy, torchvision transforms |
| MRI volume handling | nibabel |
| Optimisation | AdamW |
| Learning-rate scheduling | Cosine Annealing |
| Classification loss | Cross-Entropy Loss |
| Evaluation | scikit-learn |
| Visualisation | Matplotlib, Seaborn |
| Experiment environment | Google Colab / CUDA GPU where available |

---

## 📏 Evaluation Metrics

### Classification accuracy

\[
\mathrm{Accuracy} =
\frac{\text{Correct Predictions}}{\text{Total Predictions}}
\]

Accuracy is used to measure the proportion of correctly classified samples. It should be reported alongside class-sensitive metrics when class imbalance is present.

### Backward Transfer (BWT)

Backward Transfer measures how learning a later task changes performance on an earlier task:

\[
\mathrm{BWT} = A_{\mathrm{old, after\ new}} -
A_{\mathrm{old, before\ new}}
\]

- **Positive BWT:** Performance on the earlier task improved after learning the later task.
- **Zero BWT:** Earlier-task performance remained unchanged.
- **Negative BWT:** Earlier-task performance decreased, indicating forgetting.

BWT is relevant to the sequential CT-to-MRI experiments. It is not the principal metric in the later CT label-fraction comparison.

### Data efficiency

Data efficiency is evaluated by changing the fraction of labelled training data available to the model and comparing performance.

The key question is:

> Can a model achieve strong classification performance while using a smaller labelled subset?

### Additional metrics

The codebase includes or has considered metrics such as F1-score and ROC-AUC. These should only be reported for a particular experiment when the corresponding values were actually computed from that run.

---

## 📊 Recorded Results

### 1. DINOv2 + LoRA: Label-Fraction Comparison

The following values are the results recorded in the project’s experiment summary.

| Labelled data | ResNet-18 baseline | DINOv2 + LoRA (PEFT) | Difference |
|---:|---:|---:|---:|
| 10% | 74.85% | 75.85% | +1.00 percentage point |
| 25% | 83.23% | 86.83% | +3.60 percentage points |
| 50% | 87.82% | **94.61%** | **+6.79 percentage points** |
| 100% | 96.60% | **98.80%** | +2.20 percentage points |

<details>
<summary><strong>Result interpretation</strong></summary>

- PEFT outperformed the ResNet-18 baseline at each reported labelled-data fraction.
- At 50% labelled data, DINOv2 + LoRA achieved 94.61% accuracy, compared with 87.82% for the baseline.
- At 100% labelled data, the recorded PEFT accuracy was 98.80%, compared with 96.60% for the baseline.
- These results support further investigation of pretrained visual representations for data-efficient CT classification.

The values above are experiment-summary values, not a claim of clinical validation. For publication or independent reproduction, include the exact split manifest, random seeds, class counts, checkpoint-selection rule, and per-run metrics.

</details>

### 2. Continual-learning experiments

The continual-learning experiments compared baseline fine-tuning, EWC, replay, hybrid replay/regularisation, and GEM-based variants. Results varied across experimental runs and configurations.

The project analysis found that:
- EWC and gradient constraints could restrict adaptation when the sequential tasks shared useful information.
- Replay methods were useful to investigate retention but did not consistently solve the data limitations.
- GEM could reduce changes to previous-task performance in some runs, but this did not necessarily mean that the model had learned the new task well.
- BWT must always be interpreted together with absolute task accuracy. A near-zero BWT value alone does not demonstrate a strong model.

**To avoid mixing results from different runs, this README does not combine the earlier BWT tables into one definitive leaderboard.** A final comparison should be generated from one controlled run with a common split, seed, and evaluation protocol.

### 3. SimCLR and CLCP-MT

| Method | Recorded observation | Project interpretation |
|---|---|---|
| SimCLR | NT-Xent loss plateaued around 2.90 | Contrastive representation learning did not converge satisfactorily in the tested setup |
| CLCP-MT | Pseudo-label contribution remained near zero | The teacher did not generate enough confident pseudo-labels; cold-start behaviour limited learning |

These are diagnostic observations from the tested configurations, not general claims that SimCLR or pseudo-labelling cannot work for medical imaging.

---

## 🔍 Key Research Insights

1. **Forgetting prevention and learning ability must be evaluated together.** A method can retain old-task accuracy but still perform poorly on the new task.
2. **Task relationships matter.** If CT and MRI contain complementary information, overly restrictive continual-learning constraints may block useful transfer.
3. **Self-supervised learning depends on the training setup.** Data volume, augmentations, batch size, architecture, and optimisation all influence contrastive learning.
4. **Pseudo-labelling depends on teacher quality.** A weak initial model may fail to produce reliable high-confidence pseudo-labels.
5. **Pretrained representations can improve data efficiency.** The recorded DINOv2 + LoRA comparison was stronger than the ResNet-18 baseline at all four tested label fractions.
6. **A good result needs a careful protocol.** Data leakage, patient-level dependence, class imbalance, and inconsistent evaluation splits can make medical-imaging accuracy look better than it really is.

---

## 🧰 Installation

The project was developed primarily in notebook-based environments such as Google Colab. A CUDA-capable GPU is recommended for training foundation models, although some preprocessing and smaller experiments can run on CPU.

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd <YOUR_REPOSITORY_DIRECTORY>

python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install --upgrade pip
pip install torch torchvision
pip install numpy pandas matplotlib seaborn scikit-learn pillow tqdm
pip install nibabel requests kagglehub timm peft transformers
```

For a reproducible environment, use the versions recorded in the experiment-specific requirements file. The dependency versions above are a starting point and may need adjustment to match the original notebook environment and CUDA version.

---

## ▶️ Running the Experiments

The project contains multiple experimental stages. Run the notebook or script corresponding to the method you want to reproduce.

Recommended order:

1. Download and inspect the CT dataset.
2. Verify image paths, labels, class counts, and train/validation separation.
3. Run the ResNet-18 baseline.
4. Run the continual-learning experiments on the defined task sequence.
5. Run the SimCLR and CLCP-MT experiments.
6. Run the DINOv2 + LoRA label-fraction comparison.
7. Export predictions, metrics, plots, and checkpoints for each run.

Before comparing methods, ensure that they use the same data split and evaluation protocol. Do not compare scores produced from different splits as if they were a controlled benchmark.

---

## 📈 Visualisations

The experiments can generate plots such as:

- Training and validation loss curves.
- Training and validation accuracy curves.
- Accuracy comparison across labelled-data fractions.
- Data-efficiency curves for ResNet-18 and DINOv2 + LoRA.
- Backward Transfer comparison for continual-learning methods.
- Fisher Information visualisations for EWC.
- Confusion matrices and ROC curves, where supported by the saved predictions.

Place generated figures in a directory such as `results/figures/` and update the paths below to match the actual filenames in the repository.

<!-- Replace these example paths with the real committed figure paths. -->
<!--
![Data-efficiency comparison](results/figures/data_efficiency.png)
![BWT comparison](results/figures/backward_transfer.png)
![Training curves](results/figures/training_curves.png)
-->

---

## ⚠️ Limitations and Responsible Use

- This is a research prototype, not a clinically approved diagnostic system.
- Public datasets may not represent the patient populations, scanners, acquisition protocols, or clinical workflows of a particular hospital.
- CT and MRI have different acquisition characteristics and label definitions. Cross-modality results require careful harmonisation.
- A 2D-slice workflow does not automatically preserve all spatial information present in a 3D MRI volume.
- Image-level random splitting can cause leakage when multiple slices from the same patient appear across splits. Patient-level splitting should be used whenever patient identifiers and dataset structure allow it.
- Accuracy alone is insufficient for clinical assessment. Sensitivity, specificity, precision, recall, F1-score, ROC-AUC, calibration, and confidence intervals should be considered.
- Pseudo-labels and generated replay images can contain errors. They must not be treated as verified expert annotations.
- The reported accuracy values are experimental results from the recorded project runs and require independent reproduction before being used as clinical or publication-level evidence.

**This repository is intended for research and educational purposes only. It must not be used to make clinical decisions or replace professional medical assessment.**

---

## 🚀 Future Work

Potential next steps include:

- Reproduce the DINOv2 + LoRA comparison across multiple random seeds and patient-level splits.
- Report sensitivity, specificity, F1-score, ROC-AUC, confidence intervals, and calibration.
- Test lower labelled-data fractions and class-balanced sampling.
- Extend foundation-model adaptation to the ISLES 2022 MRI data.
- Investigate modality-aware or multi-modal feature fusion for CT and MRI.
- Combine data-efficient adaptation with continual learning while monitoring both old-task retention and new-task performance.
- Evaluate domain generalisation across datasets, scanners, and institutions.
- Explore 3D and longitudinal imaging when suitable data and labels are available.
- Validate the methods with appropriate clinical collaborators before any deployment claims.

---

## 👨‍🔬 Research Context

This work is connected to the research theme **Pattern Recognition and Understanding** and the broader objective of developing data-saving, self-supervised deep-learning approaches for continuous ischemic stroke assessment.

The research direction is motivated by the need for medical AI systems that can learn effectively from limited expert-labelled data and adapt as new imaging data becomes available.

**Research supervisor:** Professor Kavitha Muthu Subash  
**Institution:** Nagasaki University  
**Research period of related grant:** 2024–2027

---

## 📚 References and Data Sources

1. [Brain Stroke CT Image Dataset – Kaggle](https://www.kaggle.com/datasets/afridirahman/brain-stroke-ct-image-dataset)
2. [ISLES 2022 dataset – Zenodo](https://zenodo.org/records/7960856)
3. [DINOv2 – Meta AI](https://github.com/facebookresearch/dinov2)
4. [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
5. [Hugging Face PEFT documentation](https://huggingface.co/docs/peft)
6. [PyTorch documentation](https://pytorch.org/docs/stable/index.html)

---

## 📄 License

This project is released under the MIT License. See the [`LICENSE`](LICENSE) file for details. Dataset terms and conditions remain governed by their respective original sources.

---

<p align="center">
  <strong>Research is an iterative process: understand the failure, improve the method, and verify the evidence.</strong>
</p>
'''

path = Path("/mnt/data/README_Nagasaki_Stroke_Research.md")
path.write_text(readme, encoding="utf-8")
print(f"Created {path.name} ({len(readme):,} characters, {len(readme.splitlines()):,} lines).")
