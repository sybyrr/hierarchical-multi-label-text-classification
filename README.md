# Hierarchical Multi-Label Text Classification

[![English](https://img.shields.io/badge/Language-English-blue)](README.en.md)
[![Korean](https://img.shields.io/badge/Language-Korean-red)](README.md)

정답 label이 없는 Amazon 상품 리뷰를 531개 class로 분류하는 프로젝트입니다.
고려대학교 DATA304 빅데이터분석 수업의 파이널 프로젝트([Kaggle](https://www.kaggle.com/competitions/big-data-analysis-final-project))로 시작했고, 마감 이후 추가적인 공부를 위해 성능 개선을 목적으로 파이프라인을 처음부터 새로 만들었습니다.

## 과제

<img src="assets/task.png" width="820" alt="리뷰를 taxonomy의 class로 분류하는 예시">

- **Hierarchical:** Class들이 부모-자식 관계로 연결된 taxonomy를 이룹니다. 맨 위의 class 6개에서 시작해 대부분 3단계까지 내려갑니다.
- **Multi-label:** 리뷰 하나에 class가 2~3개 붙습니다. 이 class들은 taxonomy의 맨 위에서 아래로 이어지는 하나의 **path** 위에 있습니다.

과제에서 받은 자료는 다음과 같습니다. 분류 코드는 주어지지 않았습니다.

| 주어진 것 | 내용 |
|---|---|
| 상품 리뷰 | Train 29,487개, test 19,658개. **Train 리뷰에도 정답 label이 없음** |
| Class 이름 | 531개 (예: `pet supplies`, `dogs`, `food`) |
| Taxonomy | Class 사이의 부모-자식 관계 |
| Class별 keyword | Class마다 GPT로 생성한 관련 단어 10개 (예: `dogs` → dog food, dog toys, dog grooming, …) |
| LLM 사용 | GPT-4o mini 또는 무료 LLM을 1,000번까지 호출 가능 |

이 밖의 데이터는 쓸 수 없고, 사전학습 모델은 Amazon 데이터로 fine-tuning하지 않은 것만 쓸 수 있습니다. Label이 없는 test 리뷰를 학습에 쓰는 것은 허용됩니다.

## 결과

| 모델 | Kaggle Public | Kaggle Private |
|---|:---:|:---:|
| 수업 마감 때 제출한 모델 | 0.366 | 0.360 |
| 수업 마감 당시 리더보드 1위 | 0.736 | 0.733 |
| **다시 만든 모델 (최종)** | **0.745** | **0.745** |

다시 만든 모델은 네 step으로 이루어집니다. 각 step까지 진행했을 때의 점수는 다음과 같습니다.

| Step | 하는 일 | Kaggle Public | Kaggle Private |
|:---:|---|:---:|:---:|
| 1 | 사전학습된 모델로 리뷰마다 초기 label을 만듦 | 0.604 | 0.615 |
| 2 | Class를 설명하는 글을 더 모아 label을 다시 정함 | 0.706 | 0.708 |
| 3 | 모델을 학습하면서 label을 개선함 | 0.743 | 0.744 |
| 4 | 개선된 label로 최종 분류기를 학습함 | **0.745** | **0.745** |

- **평가 지표 (Samples F1):** 리뷰마다 F1 score를 구한 뒤 모든 리뷰에서 평균한 값입니다. 리뷰 하나의 F1은 `2 × 맞힌 class 수 ÷ (예측한 class 수 + 정답 class 수)`입니다. 정답이 `pet supplies`, `dogs`, `food`인 리뷰를 `pet supplies`, `dogs`, `toys`로 예측하면 2 × 2 ÷ (3 + 3) = 0.67이 됩니다.
- **리더보드:** 최종 모델은 수업 마감 당시 1위보다 점수가 높습니다. 마감 이후에 제출했으므로 공식 순위에는 반영되지 않습니다. Public과 Private 점수는 test 리뷰를 약 절반씩 나누어 계산한 값입니다.

<details>
<summary><b>논문과의 비교</b></summary>
<br>

같은 dataset(Amazon-531)을 쓴 두 논문의 점수입니다. 모두 test 리뷰 전체에서 계산한 Samples F1입니다.

| 방법 | 학습에 쓴 리뷰 | Samples F1 |
|---|---|:---:|
| TaxoClass (NAACL 2021) | train | 0.593 |
| TELEClass (WWW 2025) | train | 0.648 |
| 이 프로젝트 (Step 3을 1회만 진행) | train | 0.729 |
| 이 프로젝트 (최종 모델) | train + test | 0.745 |

- 논문마다 사용한 모델과 주어진 정보가 달라서, 같은 조건의 비교는 아닙니다. 논문 점수는 TELEClass 논문의 표에서 옮겼습니다.
- 이 프로젝트의 점수는 최종 모델을 정한 뒤 [공개된 정답](https://github.com/yzhan238/TELEClass)으로 계산했습니다. 정답은 최종 모델을 학습하거나 고르는 데 쓰지 않았습니다.

</details>

## 핵심 Challenge

- **학습용 label과 validation set이 모두 없음:** 531개 class를 구분하는 모델을 만들어야 하는데, 정답이 붙은 리뷰가 하나도 없습니다. 학습에 쓸 label부터 직접 만들어야 하고, 만든 label이 얼마나 정확한지 확인할 데이터도 없습니다.
- **모호한 정답 기준:** 정답은 리뷰를 읽고 붙인 것이 아니라 Amazon이 상품을 분류해 둔 category입니다. 그래서 리뷰 내용만으로는 정답을 알기 어려운 경우가 있습니다. 실제로 정답이 `cats`인 test 리뷰의 17%는 본문에 고양이가 아니라 개만 나옵니다.
- **Label 오류의 전파:** 모델이 만든 label(pseudo-label)에는 오류가 섞여 있고, 이 label로 학습한 모델은 오류까지 배웁니다. 학습에 쓴 리뷰의 label을 그 모델로 다시 예측해 보니 95%가 그대로였습니다. 같은 리뷰로 학습과 예측을 반복해서는 오류를 고치기 어렵습니다.

## 핵심 설계

정답이 없으므로 **label을 만들고, 고치고, 그 label로 분류기를 학습하는** 순서로 설계했습니다. 리뷰의 label은 taxonomy에 있는 path 511개 중 하나를 골라 정합니다. 그림의 오른쪽 숫자는 각 step까지 진행했을 때의 점수입니다.

<img src="assets/method.png" width="820" alt="네 step으로 이루어진 전체 파이프라인">

### Step 1. 사전학습된 NLI 모델로 초기 label 만들기

이미 학습된 언어 모델에게 리뷰와 class가 서로 맞는지 물어 초기 label을 만듭니다.

- **NLI (Natural Language Inference):** 한 문장이 참일 때 다른 문장도 참인지 판단하는 task입니다. 이 task로 학습된 모델은 "이 리뷰는 강아지 사료에 대한 글인가?" 같은 질문에 추가 학습 없이 답할 수 있습니다.
- **Label 정하기:** 리뷰와 "this product is about dogs, specifically food." 같은 문장을 DeBERTa에 넣어 class마다 확률을 구합니다. 그다음 path 위에 있는 class의 확률을 모두 곱해, 값이 가장 큰 path를 고릅니다.

### Step 2. Class embedding으로 label 다시 정하기

Step 1의 모델은 class와 부모 class의 이름만 보고 판단합니다. 그래서 class를 설명하는 글을 더 모아 label을 다시 정합니다.

- **Class embedding:** Class마다 아래 세 가지 글을 모으고, 문장 embedding 모델인 E5로 embedding을 구해 평균합니다.
  - Class 이름과 keyword
  - Step 1에서 그 class로 분류된 리뷰
  - LLM(GPT-4o mini)이 쓴 예시 리뷰. Path마다 한 번씩 호출해 5개씩 만들었습니다. 분류된 리뷰가 적은 class의 정보를 보충하며, Step 3의 학습 데이터에도 넣습니다.
- **Label 정하기:** 리뷰와 class embedding의 cosine similarity를 path마다 평균해, 값이 가장 큰 path로 label을 바꿉니다.

### Step 3. Train과 test 리뷰를 번갈아 학습하며 label 개선하기

Pseudo-label로 모델을 학습하고, 그 모델로 label을 새로 예측해 오류를 줄입니다. 모델이 배운 label을 그대로 되풀이하지 않도록 **학습에 쓰지 않은 리뷰의 label만** 예측하게 합니다.

- **번갈아 학습:** Test 리뷰로 학습한 E5가 train 리뷰의 label을 예측하고, 그 label로 학습한 새 E5가 test 리뷰의 label을 예측합니다.
- **2회 반복:** 새로 예측한 label로 같은 과정을 한 번 더 진행합니다. 매번 이전 모델을 이어서 학습하지 않고, 사전학습된 E5에서 다시 시작합니다.
- **Hard label과 soft label을 함께 학습:** 고른 path를 0과 1로 나타낸 값과, 이전 모델이 예측한 확률을 반씩 섞어 학습합니다. 어떤 path를 골랐는지와 얼마나 확신했는지를 함께 전달할 수 있습니다.

### Step 4. 최종 분류기 학습하기

Step 3에서 train과 test 리뷰에 따로 붙인 label을 BERT 하나로 함께 학습하고, 이 모델로 최종 예측을 합니다.

- **예측할 class 수:** 확률이 가장 높은 class 2개를 고르고, 세 번째 class는 확률이 0.5 이상일 때만 추가합니다.
- **비슷한 리뷰 참고:** 리뷰 하나만 보고 판단하지 않도록, E5 embedding이 가장 가까운 리뷰 5개의 평균을 1/4 비율로 섞습니다. Step 2와 3에서 label을 정할 때도 같은 방법을 씁니다.

코드는 [`teacher.py`](scripts/teacher.py)(Step 1), [`label_forms.py`](scripts/label_forms.py)(Step 2), [`both_ways.py`](scripts/both_ways.py)(Step 3), [`model.py`](src/model.py)와 [`train.py`](src/train.py)(Step 3, 4의 모델과 학습)에 있습니다.

## Contribution & Limitations

**Contribution**

- 정답이 없는 리뷰 데이터에서 시작해, 학습용 label을 만들고 개선하는 단계부터 최종 분류기를 학습하는 단계까지 전체 파이프라인을 설계하고 구현했습니다.
- Kaggle Private 점수를 수업 마감 때의 0.360에서 0.745로 올렸습니다. 마감 당시 리더보드 1위(0.733)보다 높은 점수입니다.

**Limitations**

- **Pseudo-label의 정확도:** 분석을 위해 같은 분류기를 실제 정답으로 학습해 보니 점수가 0.887이었습니다. 직접 만든 label로 학습한 최종 모델은 여기에 0.14가량 못 미칩니다. 최종 모델이 잃은 점수의 53%는 맨 위 class는 맞혔지만 두 번째 단계의 class를 틀린 리뷰에서 나옵니다.
- **드문 class:** Step 2에서 리뷰가 하나도 배정되지 않은 맨 아래 단계의 class 50개는 최종 모델도 거의 찾지 못합니다(recall 0.9%).
- **새로운 리뷰에 대한 성능:** 최종 모델은 label 없는 test 리뷰도 학습에 썼습니다. 처음 보는 리뷰에서는 점수가 더 낮을 수 있으며, train 리뷰만으로 학습했을 때의 점수는 0.729입니다.
- **Public 점수로 고른 구성:** Validation set이 없어 Kaggle Public 점수를 보며 모델 구성을 골랐습니다.

## 실행법

Python 3.12와 CUDA GPU(16GB에서 실행)가 필요합니다. 데이터는 재배포 조건을 확인하지 못해 이 저장소에 넣지 않았습니다. 아래 파일을 `data/` 폴더에 넣어 주세요. Keyword를 뺀 파일은 [TELEClass 저장소](https://github.com/yzhan238/TELEClass)의 `data/Amazon-531/`에서도 받을 수 있습니다.

| 파일 | 한 줄의 형식 | TELEClass 저장소의 파일 이름 |
|---|---|---|
| `classes.txt` | `번호<TAB>이름` | `labels.txt` |
| `class_hierarchy.txt` | `부모 번호<TAB>자식 번호` | `label_hierarchy.txt` |
| `train_corpus.txt`, `test_corpus.txt` | `번호<TAB>리뷰` | `train/corpus.txt`, `test/corpus.txt` |
| `class_related_keywords.txt` | `이름:keyword,keyword,…` | 없음 (keyword가 없으면 `이름:이름`으로 작성) |

```bash
pip install -r requirements.txt

# Step 1: 초기 label (약 9시간)
python scripts/teacher.py configs/teacher_deberta_parent_train.json
python scripts/teacher.py configs/teacher_deberta_parent_test.json

# Step 2: class embedding으로 label 다시 정하기 (약 10분)
python scripts/embed_texts.py
python scripts/label_forms.py ownkept back round1

# Step 3, 4: label 개선 2회와 최종 분류기 학습 (약 3시간, 마지막 숫자는 seed)
bash scripts/two_rounds.sh "scripts/label_forms.py ownkept" round1 round2 1
```

- 제출용 CSV는 `outputs/new/stage3_round2_forth_s1/one_rule.csv`에 저장됩니다.
- 시간은 RTX 5060 Ti 16GB 기준입니다. Seed를 바꿔 가며 여섯 번 학습한 Public 점수는 0.744~0.746이었습니다.
- LLM이 쓴 예시 리뷰는 [`path_reviews.jsonl`](outputs/llm/path_reviews.jsonl)에 들어 있어 API key가 필요 없습니다. Prompt는 [`llm_path_reviews.py`](scripts/llm_path_reviews.py)에 있습니다.

## 참고자료

- 데이터: 과제에서 제공한 Amazon-531. 원본은 J. McAuley and J. Leskovec, [Hidden Factors and Hidden Topics](https://doi.org/10.1145/2507157.2507163), RecSys 2013의 Amazon 리뷰입니다.
- TaxoClass: J. Shen et al., [TaxoClass: Hierarchical Multi-Label Text Classification Using Only Class Names](https://aclanthology.org/2021.naacl-main.335/), NAACL 2021. NLI 모델로 label을 만드는 Step 1의 바탕이 된 논문입니다.
- TELEClass: Y. Zhang et al., [TELEClass: Taxonomy Enrichment and LLM-Enhanced Hierarchical Text Classification with Minimal Supervision](https://arxiv.org/abs/2403.00165), WWW 2025. Class embedding과 LLM이 쓴 예시 리뷰(Step 2)의 바탕이 된 논문입니다.
- 사전학습 모델: [DeBERTa-v3-large NLI](https://huggingface.co/MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli) (MIT), [E5-large-v2](https://huggingface.co/intfloat/e5-large-v2) (MIT), [BERT-base-uncased](https://huggingface.co/google-bert/bert-base-uncased) (Apache-2.0)
- 코드는 두 논문의 공개 코드를 쓰지 않고 새로 작성했습니다. LLM이 쓴 예시 리뷰에는 [OpenAI 이용 약관](https://openai.com/policies/)이 적용됩니다.
