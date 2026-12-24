# Hierarchical Multi-Label Text Classification

[![English](https://img.shields.io/badge/Language-English-blue)](README.en.md)
[![Korean](https://img.shields.io/badge/Language-Korean-red)](README.md)

This project classifies Amazon product reviews into 531 classes without any labels, using only the given class names, hierarchy, and keywords.
It started as the final project for DATA304 Big Data Analysis at Korea University and was rebuilt from scratch and improved after submission.

## Results

<img src="assets/results.en.png" width="820" alt="Samples F1 by step">

| Samples F1 | Kaggle Public | Kaggle Private | Full test set |
|---|:---:|:---:|:---:|
| Course submission (Dec 2025) | 0.366 | 0.360 | 0.363 |
| **Final model** | **0.745** | **0.745** | **0.745** |

- **Samples F1:** the F1 between the predicted and the true classes of each review, averaged over reviews
- Full-test scores were computed with [publicly available labels](https://github.com/yzhan238/TELEClass) after the model was fixed. The labels were used for analysis only, including the last bar of the chart.

Example predictions of the final model. The reviews were picked for illustration, and whether each prediction is correct is not shown.

| Beginning of the review | Prediction |
|---|---|
| conair cs15tcs professional straight styles straightening iron … | beauty > hair care > styling tools |
| pet goods lion 's head double diner elevated pet feeder … | pet supplies > dogs > feeding watering supplies |
| harry potter uno special edition game … | toys games > games |

<details>
<summary><b>Comparison with papers</b></summary>
<br>

Full-test scores on the same dataset (Amazon-531). The paper scores are taken from the TELEClass paper.

| Method | Reviews used in training (all unlabeled) | Samples F1 |
|---|---|:---:|
| TaxoClass (NAACL 2021) | train | 0.593 |
| TELEClass (WWW 2025) | train | 0.648 |
| This project, train reviews only (one round, one seed) | train | 0.729 |
| This project, final model | train + test | 0.745 |

The models used to create labels and the given information differ, so this table does not rank the methods. The papers' methods were not rerun under the same conditions.

</details>

<details>
<summary><b>Effect of each component</b></summary>
<br>

| Change | Change in full-test score |
|---|:---:|
| No synthetic reviews | −0.021 |
| Labels made of probabilities only | −0.016 |
| No test reviews in training | −0.010 |
| Models relabel the reviews they learned, not the other set | −0.008 |
| Labels made of the chosen path only | −0.004 |
| One round of cross-labeling instead of two | −0.004 |
| No final classifier; the model of step ③ answers | −0.002 |
| No neighbor rule at prediction | −0.001 |

Only the final-classifier row was measured on the final configuration. The others come from an earlier configuration with slightly different rules in step ②; the first five rows use one round and one seed.

</details>

## Key Challenges

- **No labels:** Even the training reviews are unlabeled, so supervised training is not directly possible
- **Class names do not reveal their contents:** Nail polish belongs to `makeup > nails`, but by name alone `tools accessories > nail tools` looks more plausible
- **Wrong labels persist:** Self-made labels contain errors, and a model asked to relabel the reviews it learned repeats 95% of the labels it was taught

## Method

```mermaid
flowchart LR
    A["Class names,<br>hierarchy"] --> B["① Initial<br>assignment"] --> C["② Reassignment with<br>class vectors"] --> D["③ Cross-labeling<br>(two rounds)"] --> E["④ Final<br>classifier"] --> F["Answers"]
```

Each review has two or three correct classes. They are treated as **one path** from a top-level class to a subclass, and every step picks one path per review.

### ① Initial assignment

- **NLI (Natural Language Inference, deciding whether one sentence implies another) model:** computes the probability that a review implies "this product is about {parent class}, specifically {class}."
- Picks the path with the highest product of probabilities among all 511 full paths. No training

### ② Reassignment with class vectors

- **Class vector:** the mean of the class text (name + keywords) and the reviews assigned in ①, plus the mean of the synthetic reviews
- **Synthetic reviews:** five texts per path written by an LLM (Large Language Model, GPT-4o-mini). They support classes with few assigned reviews
- The first label is the path whose class vectors have the highest mean cosine similarity with the review. Texts are embedded with E5, a sentence embedding model

### ③ Cross-labeling

- An E5 model trained on the first labels of the test reviews labels the train reviews; a new E5 model trained on those labels then relabels the test reviews
- Each model labels only reviews it **was not trained on**, so it cannot simply repeat its training labels
- Two rounds (four trainings). Every training starts from the released E5 and also includes the synthetic reviews

### ④ Final classifier

- BERT is trained on the labels of both the train and test reviews. It is the only model used for prediction
- **Answer rule:** output the two most probable classes, and the third only if its probability is at least 0.5

### Training objective (③ and ④)

```math
L = \frac{1}{N}\sum_{d}\sum_{c} \mathrm{BCE}\big(y_{dc},\ \sigma(h_d^{\top} B\, e_c)\big), \qquad y_{dc} = 0.5\,\mathbb{1}[c \in \mathrm{path}_d] + 0.5\,p_{dc}
```

<br>

| Term | Meaning | Role |
|---|---|---|
| $`h_d`$ | First-token vector of review $`d`$ from E5 (③) or BERT (④) | Represents the review |
| $`e_c`$ | Trainable vector of class $`c`$, initialized with the mean word embedding of its name | Represents the class |
| $`B`$ | Matrix connecting the two vectors | Scores a review against a class |
| $`\mathbb{1}[c \in \mathrm{path}_d]`$ | 1 if class $`c`$ is on the path chosen by the previous step | Keeps the chosen label sharp |
| $`p_{dc}`$ | Probability of class $`c`$ from the previous step | Passes on how certain it was |

- BCE (Binary Cross-Entropy): a separate yes/no loss for each class. $`N`$ is the number of reviews and $`\sigma`$ the sigmoid
- Synthetic reviews are trained with their own path only, without probabilities
- $`p_{dc}`$ is a softmax over path scores for the first labels (②), and the output of the previous model afterwards
- **Neighbor rule:** the review vectors in ②, the probabilities used for labeling in ③, and the probabilities used for prediction in ④ are mixed with 1/4 of the mean over the five nearest reviews by E5 similarity

See [`simple_pipeline.py`](scripts/simple_pipeline.py) and [`label_forms.py`](scripts/label_forms.py) (②, neighbor rule), [`both_ways.py`](scripts/both_ways.py) (③), and [`model.py`](src/model.py) and [`train.py`](src/train.py) (classifier) for the implementation.

## Contributions & Limitations

**Contributions**

- Given only the data and an example of the submission format, designed and implemented the full pipeline, from label creation to the classifier.
- Raised the full-test Samples F1 from 0.363 (course submission) to 0.745.
- Compared each component with a simpler alternative, and showed through error analysis that most of the lost score comes from second-level classes.

**Limitations**

- **Second-level classes:** 53% of the lost score comes from reviews whose top-level class is right but whose second-level class is wrong. The same classifier trained on true labels scores 0.887, so making labels without supervision accounts for a large part of the gap.
- **Rare classes:** The final model finds almost none of the 50 lowest-level classes that never appear in the first labels (recall 0.9%).
- **Use of test reviews:** Unlabeled test reviews are used in training, as the assignment allows. The configuration trained on train reviews only scores 0.729.
- **Small differences:** The configuration was chosen by Kaggle Public scores. Differences below 0.003 sometimes reversed on Private.
- **LLM calls:** The final pipeline uses 511 calls, but development after submission used 2,336 in total (the assignment limit was 1,000).

## Usage

Requires Python 3.12 and a CUDA GPU (run on 16 GB). The data is not included because its redistribution terms could not be confirmed. Place these files in `data/`:

| File | Line format | Same file in `data/Amazon-531/` of the [TELEClass repository](https://github.com/yzhan238/TELEClass) |
|---|---|---|
| `classes.txt` | `id<TAB>name` | `labels.txt` |
| `class_hierarchy.txt` | `parent id<TAB>child id` | `label_hierarchy.txt` |
| `train_corpus.txt`, `test_corpus.txt` | `id<TAB>review` | `train/corpus.txt`, `test/corpus.txt` |
| `class_related_keywords.txt` | `name:keyword,keyword,…` | none (provided by the course) |

Without the keyword file, fill each line with `name:name` to use class names only.

```bash
pip install -r requirements.txt

# ① Initial assignment (about 9 hours)
python scripts/teacher.py configs/teacher_deberta_parent_train.json
python scripts/teacher.py configs/teacher_deberta_parent_test.json

# ② E5 vectors and first labels (about 10 minutes)
python scripts/embed_texts.py
python scripts/label_forms.py ownkept back round1

# ③ Two rounds of cross-labeling, ④ final classifier (about 3 hours; the last number is the seed)
bash scripts/two_rounds.sh "scripts/label_forms.py ownkept" round1 round2 1

# Answers: outputs/new/stage3_round2_forth_s1/one_rule.csv
```

- Times are for an RTX 5060 Ti 16 GB. Six trainings of the same configuration scored 0.7443–0.7458 on Public.
- The synthetic reviews are included in [`outputs/llm/path_reviews.jsonl`](outputs/llm/path_reviews.jsonl), so no API key is needed. The prompt is in [`llm_path_reviews.py`](scripts/llm_path_reviews.py).

## References

| Item | Source | License / use |
|---|---|---|
| Data | Amazon-531, provided by the course (Amazon reviews from McAuley and Leskovec, RecSys 2013) | Not included; redistribution terms not confirmed |
| Base code | None (the course provided only an example notebook for the submission format) | – |
| TaxoClass | [Shen et al., NAACL 2021](https://aclanthology.org/2021.naacl-main.335/) | Starting point of ①, implemented from the paper |
| TELEClass | [Zhang et al., WWW 2025](https://arxiv.org/abs/2403.00165) | Starting point of the class vectors and synthetic reviews in ②; no code from its repository is used |
| NLI model | [DeBERTa-v3-large-mnli-fever-anli-ling-wanli](https://huggingface.co/MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli) | MIT |
| E5 | [e5-large-v2](https://huggingface.co/intfloat/e5-large-v2) | MIT |
| BERT | [bert-base-uncased](https://huggingface.co/google-bert/bert-base-uncased) | Apache-2.0 |
| Synthetic reviews | Generated with GPT-4o-mini | Subject to the [OpenAI terms](https://openai.com/policies/) |
