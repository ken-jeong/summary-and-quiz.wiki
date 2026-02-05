## 1. 프로젝트 개요

한국어 텍스트를 입력받아 요약문과 퀴즈를 자동 생성하는 AI 학습 도우미.

```
[Input] 긴 한국어 텍스트
    ↓
[Processing] LLaMA 3.2 Korean Bllossom (5B)
    ↓
[Output] 요약문 + 퀴즈(문제/정답)
```

---

## 2. 시스템 아키텍처

### 2.1 컴포넌트 구조

```
┌─────────────────────────────────────────────────────────────┐
│                         CLI Layer                           │
│                        (cli.py)                             │
│  - argparse 기반 인터페이스                                  │
│  - 파일/stdin 입력 처리                                      │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                    Generator Layer                          │
│                    (generator.py)                           │
│  ┌─────────────────────────────────────────────────────┐   │
│  │             SummaryQuizGenerator                     │   │
│  │  - load_model(): 모델 로드                           │   │
│  │  - generate(): 텍스트 생성                           │   │
│  │  - summarize() / create_quiz(): 편의 메서드          │   │
│  │  - _extract_response(): 응답 파싱                    │   │
│  └─────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                   Configuration Layer                       │
│                      (config.py)                            │
│  - 모델 설정 (model_name, torch_dtype, device_map)          │
│  - 생성 설정 (max_new_tokens, temperature)                  │
│  - 프롬프트 템플릿 및 토큰 패턴                              │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                   HuggingFace Transformers                  │
│  - MllamaForConditionalGeneration                           │
│  - MllamaProcessor                                          │
└─────────────────────────────────────────────────────────────┘
```

### 2.2 데이터 흐름

```
사용자 입력
    │
    ▼
┌────────────────┐
│  Input Text    │  "긴 텍스트..."
└────────────────┘
    │
    ▼
┌────────────────┐
│ Prompt Build   │  summary_prompt + text
└────────────────┘     ↓
                  "다음 텍스트를 요약해줘: 긴 텍스트..."
    │
    ▼
┌────────────────┐
│ Chat Template  │  apply_chat_template()
└────────────────┘     ↓
                  <|start_header_id|>user<|end_header_id|>...
    │
    ▼
┌────────────────┐
│  Tokenize      │  processor(text, return_tensors="pt")
└────────────────┘
    │
    ▼
┌────────────────┐
│  Generate      │  model.generate(**inputs)
└────────────────┘
    │
    ▼
┌────────────────┐
│  Decode        │  processor.decode(output)
└────────────────┘
    │
    ▼
┌────────────────┐
│  Extract       │  regex로 assistant 응답 추출
└────────────────┘
    │
    ▼
 요약 결과
```

---

## 3. 모델

### 3.1 프로덕션 모델: LLaMA 3.2 Korean Bllossom

#### 모델 정보

| 항목 | 값 |
|------|-----|
| 모델명 | `Bllossom/llama-3.2-Korean-Bllossom-AICA-5B` |
| 파라미터 | 5B |
| 기반 | Meta LLaMA 3.2 |
| 특화 | 한국어 파인튜닝 (Bllossom) |
| 정밀도 | bfloat16 (메모리 최적화) |

#### 모델 선정 이유

| 고려 사항 | OpenAI API | 로컬 LLaMA |
|-----------|------------|------------|
| 비용 | 사용량 비례 과금 | 초기 셋업 후 무료 |
| 한국어 성능 | 양호 | Bllossom 파인튜닝으로 우수 |
| 프라이버시 | 외부 서버 전송 | 로컬 처리 |
| 오프라인 | 불가 | 가능 |

#### 생성 파라미터

```python
@dataclass
class Config:
    # 모델 설정
    model_name: str = "Bllossom/llama-3.2-Korean-Bllossom-AICA-5B"
    torch_dtype: torch.dtype = torch.bfloat16  # 메모리 절반 사용
    device_map: str = "auto"                   # 자동 GPU 할당

    # 생성 설정
    max_new_tokens: int = 256    # 최대 생성 토큰 수
    temperature: float = 0.1    # 낮을수록 일관된 출력
    use_cache: bool = False     # KV 캐시 비활성화
```

| 파라미터 | 값 | 설명 |
|----------|-----|------|
| `temperature` | 0.1 | 요약/번역 등 일관성 필요 작업에 적합 (0.7~1.0은 창의적 글쓰기용) |
| `max_new_tokens` | 256 | 요약문 길이 제한 |
| `torch_dtype` | bfloat16 | fp32 대비 메모리 50% 절감, 성능 저하 최소 |
| `device_map` | auto | 가용 GPU에 자동 분산 |

#### 토큰 패턴 및 응답 추출

모델 출력 형식:
```
<|start_header_id|>assistant<|end_header_id|>실제 응답 내용<|eot_id|>
```

응답 추출 정규식:
```python
# Primary pattern
response_pattern = r'<\|start_header_id\|>assistant<\|end_header_id\|>(.*?)<\|eot_id\|>'

# Fallback pattern (형식 변형 대응)
fallback_pattern = r'assistant<\|end_header_id\|>\s*(.*?)(?:<\||$)'
```

### 3.2 파인튜닝 실습: KoT5

리소스 제약으로 프로덕션에는 pre-trained 모델을 사용했지만, 학습 목적으로 KoT5 파인튜닝을 실습.

#### 모델 및 데이터셋

| 구분 | 값 |
|------|-----|
| 베이스 모델 | `noahkim/KoT5_news_summarization` |
| 데이터셋 | `daekeun-ml/naver-news-summarization-ko` |
| 샘플링 | train 5%, validation 5% |

#### 데이터 전처리

```python
def preprocess_data(examples):
    inputs = examples['document']  # 원문
    targets = examples['summary']  # 요약문

    # 입력 토큰화 (max_length=512)
    model_inputs = tokenizer(
        inputs,
        max_length=512,
        truncation=True,
        padding="max_length"
    )

    # 타겟 토큰화 (max_length=128)
    with tokenizer.as_target_tokenizer():
        labels = tokenizer(
            targets,
            max_length=128,
            truncation=True,
            padding="max_length"
        )

    model_inputs['labels'] = labels['input_ids']
    return model_inputs
```

#### 학습 설정

```python
Seq2SeqTrainingArguments(
    output_dir="./results",
    evaluation_strategy="epoch",     # 에포크마다 검증
    learning_rate=5e-5,              # 학습률
    per_device_train_batch_size=8,   # 배치 크기
    per_device_eval_batch_size=8,
    num_train_epochs=3,              # 에포크 수
    fp16=True,                       # Mixed Precision
    predict_with_generate=True,      # 생성 기반 검증
    save_total_limit=2,              # 체크포인트 제한
)
```

#### 리소스 한계 및 대응

**문제**: 개인 PC/Colab 환경에서 sLLM 직접 파인튜닝 시 학습 시간 과다, 성능 저하

**시도한 최적화**:
- `batch_size` 최소화
- `gradient_accumulation` 적용
- 모델 양자화 (Quantization)

**결론**: Pre-trained 모델 사용으로 전환

---

## 4. 핵심 모듈

### 4.1 Config (`config.py`)

설정값 중앙 관리를 위한 dataclass.

```python
@dataclass
class Config:
    # 모델 설정
    model_name: str = "Bllossom/llama-3.2-Korean-Bllossom-AICA-5B"
    torch_dtype: torch.dtype = torch.bfloat16
    device_map: str = "auto"

    # 생성 설정
    max_new_tokens: int = 256
    temperature: float = 0.1
    use_cache: bool = False

    # 프롬프트
    summary_prompt: str = "다음 텍스트를 요약해줘: "
    quiz_prompt: str = "다음 텍스트로 문제와 정답을 1개만 만들어줘: "

    # 토큰 패턴
    response_pattern: str = r'<\|start_header_id\|>assistant<\|end_header_id\|>(.*?)<\|eot_id\|>'
    eos_token: str = "<|eot_id|>"

    def validate(self) -> None:
        """설정값 유효성 검증"""
        if self.max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        if not 0.0 <= self.temperature <= 2.0:
            raise ValueError("temperature must be between 0.0 and 2.0")
```

### 4.2 SummaryQuizGenerator (`generator.py`)

메인 생성기 클래스. Context Manager 패턴 지원.

#### 클래스 구조

```python
class SummaryQuizGenerator:
    def __init__(self, config: Optional[Config] = None)

    # 모델 관리
    def load_model(self) -> None
    def unload_model(self) -> None

    # 생성 메서드
    def generate(self, mode: Literal["summary", "quiz"], text: str) -> str
    def summarize(self, text: str) -> str
    def create_quiz(self, text: str) -> str
    def summarize_and_quiz(self, text: str) -> dict

    # 내부 메서드
    def _extract_response(self, output_text: str) -> str

    # Context Manager
    def __enter__(self)
    def __exit__(self, exc_type, exc_val, exc_tb)
```

#### 사용 예시

```python
# Context Manager 사용 (권장)
with SummaryQuizGenerator() as gen:
    result = gen.summarize_and_quiz(text)
# 자동으로 GPU 메모리 해제

# 커스텀 설정
config = Config(temperature=0.3, max_new_tokens=512)
gen = SummaryQuizGenerator(config)
```

### 4.3 CLI (`cli.py`)

터미널 인터페이스.

#### 사용법

```bash
# 요약만
python -m src.cli --mode summary --input article.txt

# 퀴즈만
python -m src.cli --mode quiz --input summary.txt

# 요약 + 퀴즈
python -m src.cli --mode both --input article.txt --output result.txt

# 옵션
--model        # 모델 지정
--temperature  # 생성 temperature (기본: 0.1)
--max-tokens   # 최대 토큰 수 (기본: 256)
--verbose      # 상세 로깅
```

---

## 5. 평가 시스템

### 5.1 ROUGE (Recall-Oriented Understudy for Gisting Evaluation)

N-gram 기반 정량적 평가.

```python
from rouge_score import rouge_scorer

scorer = rouge_scorer.RougeScorer(
    ["rouge1", "rouge2", "rougeL"],
    use_stemmer=True
)
scores = scorer.score(reference, generated)
```

| 지표 | 측정 내용 |
|------|----------|
| ROUGE-1 | 단일 단어(unigram) 중복률 |
| ROUGE-2 | 두 단어(bigram) 중복률 - 단어 순서/연결성 |
| ROUGE-L | LCS(최장공통부분수열) 기반 - 순서와 자연스러움 |

### 5.2 BERTScore

BERT 임베딩 기반 의미적 유사도 평가.

```python
from bert_score import score

precision, recall, f1 = score(
    hypotheses,    # 생성된 요약 리스트
    references,    # 참조 요약 리스트
    lang="ko",     # 한국어
    verbose=True
)
```

| 지표 | 측정 내용 |
|------|----------|
| Precision | 생성 요약이 참조와 의미적으로 일치하는 정도 |
| Recall | 참조 요약의 의미를 생성 요약이 포함하는 정도 |
| F1 | Precision과 Recall의 조화평균 |

### 5.3 배치 평가 구현

```python
batch_size = 8

for i in range(0, len(test_data), batch_size):
    batch = test_data.select(range(i, min(i + batch_size, len(test_data))))

    # 토큰화 및 GPU 전송
    inputs = tokenizer(
        batch["document"],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=512
    ).to(device)

    # 요약 생성
    summary_ids = model.generate(
        inputs["input_ids"],
        max_length=128,
        num_beams=4,           # Beam Search
        early_stopping=True
    )

    generated = tokenizer.batch_decode(summary_ids, skip_special_tokens=True)

    # ROUGE 계산
    for ref, gen in zip(batch["summary"], generated):
        scores = rouge_scorer.score(ref, gen)
        # 결과 저장...
```

### 5.4 ROUGE vs BERTScore 비교

| 특성 | ROUGE | BERTScore |
|------|-------|-----------|
| 기반 | N-gram 매칭 | BERT 임베딩 |
| 속도 | 빠름 | 느림 (모델 추론 필요) |
| 의미 반영 | 제한적 | 우수 |
| 동의어 인식 | 불가 | 가능 |
| 사용 시기 | 빠른 평가, 단어 정확도 | 의미 보존 확인 |

**권장**: 두 지표 병행 사용으로 균형 잡힌 평가

---

## 6. 최적화

### 6.1 메모리 최적화

| 기법 | 구현 | 효과 |
|------|------|------|
| bfloat16 | `torch_dtype=torch.bfloat16` | 메모리 50% 절감 |
| device_map | `device_map="auto"` | 자동 GPU 분산 |
| Context Manager | `with SummaryQuizGenerator() as gen:` | 사용 후 자동 해제 |

### 6.2 메모리 해제

```python
def unload_model(self) -> None:
    if self._is_loaded:
        del self.model
        del self.processor
        self.model = None
        self.processor = None
        self._is_loaded = False

        if torch.cuda.is_available():
            torch.cuda.empty_cache()  # GPU 캐시 정리
```

---

## 7. 개발 환경

### 7.1 하드웨어

| 구분 | 사양 |
|------|------|
| GPU | NVIDIA GeForce GTX 1070 (8GB VRAM) |
| CUDA / cuDNN | 12.4 / 9.6 |

### 7.2 소프트웨어

| 구분 | 버전 |
|------|------|
| OS | Windows 10 |
| Python | 3.12.8 (Miniconda) |
| PyTorch | 2.5.1+cu124 |

### 7.3 의존성

```
# Core
torch>=2.0.0
transformers>=4.40.0

# Evaluation
rouge-score>=0.1.2
bert-score>=0.3.13

# Data
pandas>=2.0.0
datasets>=2.14.0

# Visualization
matplotlib>=3.7.0
seaborn>=0.12.0

# Utility
tqdm>=4.65.0

# Development
pytest>=7.0.0
pytest-cov>=4.0.0
```

---

## 8. 참고

- [Bllossom LLaMA 3.2 Korean](https://huggingface.co/Bllossom/llama-3.2-Korean-Bllossom-AICA-5B)
- [KoT5 News Summarization](https://huggingface.co/noahkim/KoT5_news_summarization)
- [Naver News Summarization Dataset](https://huggingface.co/datasets/daekeun-ml/naver-news-summarization-ko)
- [HuggingFace Transformers](https://huggingface.co/docs/transformers)
- [ROUGE Score](https://github.com/google-research/google-research/tree/master/rouge)
- [BERTScore](https://github.com/Tiiiger/bert_score)