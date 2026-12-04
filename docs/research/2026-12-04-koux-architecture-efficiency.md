# koux 아키텍처 효율성 조사: "전부 LLM" vs "탐지 후 교정"

- 작성일: 2026-12-04
- 질문: 추출된 모든 한국어 UI 문구를 LLM 한 번으로 판정과 재작성까지 처리하는 현재 구조가 효율적인가? 작은 분류기나 탐지기를 앞에 두는 편이 나은가? 관련 문헌이 있는가?
- 참고: 사용자가 말한 "JEV"는 정확한 명칭을 확인하지 못했다. 이 문서에서는 "인코더 기반의 작은 분류기/탐지기"라는 뜻으로 읽었다.

## 0. 현재 상태 요약

- 파이프라인: 규칙 기반 추출기 → 로컬 LLM(Ollama `gemma3:12b`) 단일 패스. 20개씩 배치로 보내고 항목마다 `{id, changed, polished, reason}` JSON을 받는다.
- 성능: 24GB Mac에서 디코딩 약 11 tok/s, 단일 항목 지연 p50 6.4s / p95 9s.
- 병목은 출력 디코딩이다. 대부분의 항목은 고칠 필요가 없는데도 `polished`(원문 복사)와 `reason`을 매번 생성한다.

핵심만 말하면 이렇다. 지연의 대부분은 "판정"이 아니라 "출력 토큰 수"에서 나온다. 그래서 첫 번째 질문은 "분류기를 붙일까"가 아니라 "LLM이 쓸데없이 쓰는 토큰을 어떻게 없앨까"여야 한다. 아래 문헌도 대체로 같은 방향을 가리킨다.

## 1. 단일 패스 재작성 vs 탐지 후 교정 (GEC·텍스트 편집 문헌)

### 1.1 "다시 쓰지 말고 태깅하라" 계열

입력과 출력이 대부분 겹치는 작업에서는 전체 문장을 다시 생성하지 말고 편집 연산만 예측하자는 흐름이 꾸준히 있었다.

- **GECToR** (Omelianchuk et al., BEA 2020): 토큰마다 KEEP/DELETE/REPLACE 같은 변환 태그를 붙이는 인코더 기반 GEC다. 저자들은 Transformer seq2seq GEC보다 추론이 최대 10배 빠르다고 보고했다.
- **LaserTagger** (Malmi et al., EMNLP 2019): 유지·삭제·구절 삽입 태그로 텍스트를 편집한다. 저자들은 추론 시 비슷한 seq2seq보다 "두 자릿수 배 이상" 빠를 수 있다고 주장한다.
- **Seq2Edits** (Stahlberg & Kumar, EMNLP 2020): 출력을 "구간 교체 또는 유지" 편집의 나열로 모델링한다. 추론 비용이 목표 토큰 수가 아니라 편집 수에 비례하므로, GEC에서 전체 시퀀스 모델보다 최대 5.2배 빠르다고 보고했다.
- **EdiT5** (Mallinson et al., Findings of EMNLP 2022): 반자기회귀 편집 모델이다. 작업에 따라 seq2seq 대비 최대 25배 빠르다고 보고했다.

주의할 점이 있다. 이 속도 배수는 모두 **Transformer seq2seq 기준선 대비**이고 GPU 환경에서 측정한 값이다. koux의 지연 예측으로 그대로 옮기면 안 된다. 가져올 교훈은 숫자가 아니라 원리다. **출력 길이가 지연을 결정하니, 바뀌지 않는 부분은 생성하지 말라.**

또 하나, 이 모델들은 "최소 편집"형 GEC(맞춤법·문법)를 겨냥한다. koux가 하는 일은 어조·간결성·UI 관례에 맞춘 **스타일 다듬기**에 가깝다. 재작성 폭이 더 넓으므로 태깅 모델을 그대로 대체재로 쓰기는 어렵고, 유추로만 적용해야 한다.

### 1.2 탐지기를 교정에 쓰는 구조

- **Yuan et al. (EMNLP 2021)**: ELECTRA 기반 이진 오류 탐지기를 다중 클래스로 확장했다. 그 출력을 (1) 교정 모델 파인튜닝의 보조 입력과 (2) N-best 교정 후보 재순위화에 사용했다. 탐지기를 "게이트"로 쓴 것이 아니라 교정기의 보조 신호로 썼다는 점이 눈에 띈다.

즉 "탐지 → 교정" 구조는 문헌에 분명히 있다. 다만 주된 목적은 속도보다 정밀도 향상이었다.

### 1.3 LLM의 과교정(overcorrection)

- **Fang et al. (arXiv 2023)**: ChatGPT GEC를 평가했다. 출력이 매우 유창한 것은 부분적으로 최소 편집 원칙을 따르지 않는 **과교정 경향** 때문이라고 분석했다.
- **Coyne et al. (arXiv 2023)**: GPT-3.5/GPT-4를 주요 GEC 벤치마크에서 평가했다. 문장 단위 수정에서는 성능이 좋았고 GPT-4는 JFLEG 최고점을 기록했다. 프롬프트 형식에 따라 이상하거나 문제가 되는 출력이 나온다는 점도 분석했다.
- **Davis et al. (Findings of ACL 2024)**: 오픈소스 LLM 7종과 상용 LLM 3종을 비교했다. LLM이 지도학습 GEC 모델을 일관되게 이기지는 못했다. 예외는 최소 편집이 아니라 유창성 교정 벤치마크에서의 상용 LLM이었다.

koux에 주는 함의는 두 가지다. 첫째, "고칠 필요 없음"을 지키는 능력이 LLM의 약점일 수 있다. 그러니 `changed=false` 판정의 정밀도도 따로 측정해야 한다. 둘째, 반대로 게이트를 두면 과교정은 구조적으로 줄어든다. 게이트를 통과하지 못한 항목은 아예 재작성 기회를 얻지 못하기 때문이다.

## 2. 캐스케이드와 라우팅: 싼 모델 먼저, 필요할 때만 비싼 모델

- **FrugalGPT** (Chen, Zaharia, Zou, arXiv 2023): 여러 LLM을 순차적으로 부르는 캐스케이드다. 최고 단일 모델(GPT-4) 성능을 비용을 최대 98% 줄이면서 맞출 수 있다고 보고했다.
- **RouteLLM** (Ong et al., arXiv 2024): 선호도 데이터로 학습한 라우터가 강한 모델과 약한 모델 중 하나를 고른다. 일부 경우 품질 손실 없이 비용을 2배 이상 줄였다고 보고했다.
- **Hybrid LLM** (Ding et al., ICLR 2024): 질의 난이도와 원하는 품질 수준을 예측해서 작은 모델과 큰 모델 중 하나로 보낸다. 품질 저하 없이 큰 모델 호출을 최대 40% 줄였다고 보고했다.

이 연구들은 **LLM끼리**, 그것도 **API 비용** 관점에서 라우팅한다. "인코더 분류기 → LLM 재작성기" 구조와 정확히 같지는 않다. 그래도 일반 원리는 그대로 적용된다. **대부분의 입력이 쉬운(=고칠 필요 없는) 경우라면, 싼 판정기로 걸러낸 뒤 나머지만 비싼 모델에 보내는 것이 이득이다.** 이득의 크기는 (a) 걸러지는 비율, (b) 판정기 비용, (c) 판정기가 놓치는 비율에 좌우된다.

## 3. 한국어 GEC 자료

- **Yoon et al. (ACL 2023), "Towards standardizing Korean Grammatical Error Correction"**: Kor-Lang8, Kor-Native, Kor-Learner 세 데이터셋을 공개했다. 한국어 오류 유형 14종으로 자동 주석을 다는 KAGAS도 함께 제안했다.
- **K-NCT** (Koo et al., IEEE Access 2022): 한국어 GEC 골드 스탠더드 테스트셋으로 3,000문장이다. 띄어쓰기 500, 문장부호 500, 숫자 500, 맞춤법·문법 1,500으로 구성된다.

이 자료들은 학습자 오류, 맞춤법, 띄어쓰기 중심이다. **UI 문구의 어조, 간결성, 존댓말 일관성, 버튼 라벨 관례 같은 koux의 판정 기준과는 맞지 않는다.** 일반 맞춤법 탐지기를 사전학습하는 데는 쓸 수 있다. 하지만 "이 UI 문구를 고쳐야 하는가"를 가르치는 분류기의 라벨은 결국 koux가 직접 만들어야 한다(5장 참고). 한국어 UI 문구 다듬기를 직접 다룬 공개 데이터셋이나 논문은 이번 조사에서 찾지 못했다.

## 4. 출력 길이 줄이기와 디코딩 가속

### 4.1 바뀐 것만 출력하기

1.1의 태깅·편집 모델 문헌은 LLM 프롬프트 설계에도 그대로 적용된다. 변경이 없는 항목은 `{"id":3,"changed":false}`만 출력하게 하고, 변경 항목만 `polished`와 짧은 `reason`을 쓰게 하면 된다. 출력 토큰이 곧 지연이므로 효과가 가장 직접적이다. (현재 구현 중인 "compact unchanged rows"가 이것이다.)

간단한 추정을 해 보자(현재 측정치 기반의 추정, 실측 아님). 11 tok/s에서 완전한 행 하나가 40~60토큰이면 3.5~5.5초다. 축약 행이 10토큰 안팎이면 약 1초다. 대부분의 항목이 무변경이라면 배치 전체 지연이 몇 배 단위로 줄어들 수 있다.

### 4.2 투기적 디코딩과 프롬프트 룩업 디코딩

- **Speculative decoding** (Leviathan et al., ICML 2023): 작은 초안 모델이 토큰 여러 개를 제안하고 큰 모델이 한 번에 검증한다. 출력은 동일하고, T5-XXL에서 2~3배 가속을 보고했다.
- **Shallow Aggressive Decoding** (Sun et al., ACL 2021): GEC는 출력이 입력을 대부분 복사한다는 점을 이용해 입력을 그대로 초안으로 삼고 병렬 검증한다. 탐욕적 디코딩과 같은 결과를 내면서 Transformer-big 대비 온라인 추론을 약 10배 가속했다고 보고했다.
- **LLMA / Inference with Reference** (Yang et al., arXiv 2023): 문맥과 출력이 많이 겹치는 상황에서 참조 텍스트의 구간을 복사해 초안으로 쓴다. LLM에서 탐욕적 디코딩과 같은 출력으로 2배 이상 가속했다.
- **Prompt Lookup Decoding** (Saxena, GitHub): 초안 모델 대신 프롬프트에서 n-gram을 찾아 후속 토큰을 제안한다. Mistral-7B, A100 환경의 요약·문맥 QA에서 평균 약 2.4배를 보고했다.

서빙 스택 지원 현황(2026-12 확인):
- **llama.cpp**: `llama-server`에 초안 모델 방식과 함께 추가 모델 없이 토큰 이력에서 n-gram을 찾는 draftless 모드 계열이 문서화되어 있다.
- **vLLM**: `speculative_config`의 `"method": "ngram"`으로 프롬프트 룩업 방식을 지원한다(Mac 로컬 환경에는 적합하지 않다).
- **Ollama**: 공식 블로그(2026-06-29)에 따르면 Ollama 0.31 이상의 MLX 경로에서 Gemma 4 12B에 multi-token prediction 기반 가속이 들어갔다(Aider polyglot에서 평균 "거의 90% 빠름", M5 Max). 이 가속이 `gemma3:12b`나 `gemma4:26b-a4b`에도 적용되는지, n-gram/초안 모델 옵션을 사용자에게 노출하는지는 **확인하지 못했다.**

koux에 적용할 때의 한계: 4.1을 적용하고 나면 출력에 남는 복사 구간은 "변경된 항목의 `polished`"뿐이다. 이 부분은 원문과 상당히 겹치므로 프롬프트 룩업이 여전히 도움이 된다. 하지만 가속할 대상 자체가 크게 줄었으므로 추가 이득은 4.1보다 작다.

## 5. koux에 주는 함의 (우선순위순)

### ① 무변경 행 축약 출력 — 이미 진행 중, 최우선

- 근거: 1.1(편집만 출력), 4.1. 비용이 거의 없고 지연 개선 효과가 가장 크다.
- 추가 제안: 변경 행의 `reason`도 길이를 제한한다(예: 한 구절). `reason`은 사람이 읽는 부가 정보이므로 짧게 해도 품질 손실이 작다.
- 측정: 배치당 출력 토큰 수, p50/p95를 축약 전후로 비교한다. 무변경 판정의 정밀도와 재현율도 같은 eval 셋으로 함께 본다.

### ② 같은 LLM으로 "고칠까?" 게이트 패스를 따로 두는 것은 권하지 않음

- ①을 적용하면 LLM 단일 패스가 이미 사실상 "판정 + 필요할 때만 재작성"이 된다. 같은 모델로 판정 패스를 분리하면 프롬프트 처리(prefill)를 두 번 하게 되고, 무변경 행의 출력 절약분은 ①이 이미 가져간다.
- 예외: 판정과 재작성에 **서로 다른 모델**을 쓸 때다(예: 판정은 작은 모델, 재작성은 `gemma4:26b-a4b`). 이 경우 2장의 캐스케이드 구조가 되므로 eval로 검증해 볼 가치가 있다.

### ③ 서빙 스택의 프롬프트 룩업 / 투기적 디코딩 — 저비용 실험

- 근거: 4.2. 출력이 동일한(lossless) 방식이라 품질 위험이 없다.
- 다만 ① 이후에는 변경 행에만 효과가 있으므로 기대치는 보수적으로 잡는다. Ollama에서 노출되는 옵션이 없다면 llama.cpp `llama-server`의 draftless n-gram 모드로 같은 모델을 띄워 A/B 측정하는 것이 가장 싸다.
- 서버 후보인 Gemma 4 계열은 Ollama MLX 경로의 MTP 가속 대상인지 먼저 확인한다.

### ④ 인코더 분류기 게이트 — 조건이 맞을 때만

- 이점: LLM 호출 자체를 없앤다. 수십 ms 수준의 판정으로 무변경 항목을 걸러내므로 LLM에는 소수만 간다(2장 원리). 1.3의 과교정도 구조적으로 줄어든다.
- 위험: **게이트의 놓침(false negative)은 조용히 사라진다.** 고쳐야 할 문구가 그대로 배포되고 아무도 모른다. 따라서 재현율 우선으로 임계값을 잡아야 하고, 그만큼 걸러지는 비율이 줄어든다.
- 사용자가 규칙 기반 필터를 거부한 이유인 **문맥 의존성**은 분류기에도 그대로 해당한다. 같은 "확인"이 버튼이면 괜찮고 오류 메시지 본문이면 부족할 수 있다. 그래서 분류기 입력에는 문구뿐 아니라 추출기가 아는 문맥(JSX 요소/속성 종류, 주변 코드 한 줄, 파일 경로 등)을 함께 넣어야 한다. 이 정보를 넣으면 규칙 필터와 달리 문맥을 학습할 수 있다는 점이 분류기의 존재 이유다.
- 언제 이득인가:
  - 처리량이 커서 LLM 호출 수가 비용·지연의 주요인일 때(예: 서버에서 다수 저장소를 지속 스캔).
  - ①~③ 적용 후에도 지연 목표를 못 맞출 때.
  - 무변경 비율이 높고 안정적일 때(게이트가 걸러낼 몫이 클 때).
- 필요한 라벨 데이터:
  - 3장의 한국어 GEC 데이터는 기준이 달라 직접 쓸 수 없다.
  - 현실적인 경로는 **koux 자신의 LLM 판정 로그(`changed` + 문맥)를 약한 라벨로 모으고, 사람이 일부를 검수해 골드셋을 만드는 것**이다(LLM 증류). 특히 `changed=true` 쪽과 경계 사례를 우선 검수한다.
  - 규모에 대한 문헌 근거는 이번 조사에서 확인하지 못했다. 수천 건 단위로 시작해 학습 곡선을 보며 늘리는 방식을 제안한다.
  - 평가 지표: 게이트 재현율(놓친 "고칠 문구" 비율)을 최우선으로, 그다음 걸러낸 비율, 지연 순으로 본다.
- 모델 후보: 한국어 지원 인코더(다국어 또는 한국어 사전학습 BERT/ELECTRA 계열)를 이진 분류로 파인튜닝한다. 1.2의 Yuan et al.처럼 탐지 점수를 LLM 프롬프트에 힌트로 넘기는 변형도 가능하다.

### ⑤ 태깅형 편집 모델로 재작성까지 대체 — 현재로서는 비추천

- 1.1의 모델들은 최소 편집형 GEC에 강하다. koux의 스타일 다듬기는 재작성 폭이 넓고 학습 데이터도 없다. 판정은 분류기에, 재작성은 LLM에 맡기는 분업이 더 현실적이다.

### 결론

"전부 LLM"이 비효율적인 이유는 LLM이 판정을 해서가 아니라 **판정 결과와 상관없이 긴 출력을 생성해서**다. 문헌(태깅 편집, aggressive decoding, 캐스케이드)이 공통으로 말하는 것은 "바뀌지 않는 것은 생성하지 말고, 쉬운 입력은 싸게 처리하라"는 원리다. koux에서는 ① 축약 출력 → ③ lossless 디코딩 가속 순으로 먼저 적용한다. 인코더 게이트(④)는 처리량이 커지고 라벨이 쌓였을 때 재현율 기준으로 검증한 뒤 도입하는 것이 합리적이다.

## 참고문헌

1. Omelianchuk, K., Atrasevych, V., Chernodub, A., Skurzhanskyi, O. (2020). GECToR – Grammatical Error Correction: Tag, Not Rewrite. BEA Workshop. https://arxiv.org/abs/2005.12592
2. Malmi, E., Krause, S., Rothe, S., Mirylenka, D., Severyn, A. (2019). Encode, Tag, Realize: High-Precision Text Editing. EMNLP. https://arxiv.org/abs/1909.01187
3. Stahlberg, F., Kumar, S. (2020). Seq2Edits: Sequence Transduction Using Span-level Edit Operations. EMNLP. https://arxiv.org/abs/2009.11136
4. Mallinson, J., Adamek, J., Malmi, E., Severyn, A. (2022). EdiT5: Semi-Autoregressive Text-Editing with T5 Warm-Start. Findings of EMNLP. https://arxiv.org/abs/2205.12209
5. Yuan, Z. et al. (2021). Multi-Class Grammatical Error Detection for Correction: A Tale of Two Systems. EMNLP. https://aclanthology.org/2021.emnlp-main.687/
6. Fang, T. et al. (2023). Is ChatGPT a Highly Fluent Grammatical Error Correction System? A Comprehensive Evaluation. arXiv. https://arxiv.org/abs/2304.01746
7. Coyne, S., Sakaguchi, K., Galvan-Sosa, D., Zock, M., Inui, K. (2023). Analyzing the Performance of GPT-3.5 and GPT-4 in Grammatical Error Correction. arXiv. https://arxiv.org/abs/2303.14342
8. Davis, C. et al. (2024). Prompting open-source and commercial language models for grammatical error correction of English learner text. Findings of ACL. https://arxiv.org/abs/2401.07702
9. Chen, L., Zaharia, M., Zou, J. (2023). FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance. arXiv. https://arxiv.org/abs/2305.05176
10. Ong, I. et al. (2024). RouteLLM: Learning to Route LLMs with Preference Data. arXiv. https://arxiv.org/abs/2406.18665
11. Ding, D. et al. (2024). Hybrid LLM: Cost-Efficient and Quality-Aware Query Routing. ICLR. https://arxiv.org/abs/2404.14618
12. Yoon, S. et al. (2023). Towards standardizing Korean Grammatical Error Correction: Datasets and Annotation. ACL. https://arxiv.org/abs/2210.14389
13. Koo, S. et al. (2022). K-NCT: Korean Neural Grammatical Error Correction Gold-Standard Test Set Using Novel Error Type Classification Criteria. IEEE Access. https://doaj.org/article/3957d196aad341fd889e522dac27d65a (데이터: https://github.com/seonminkoo/K-NCT)
14. Leviathan, Y., Kalman, M., Matias, Y. (2023). Fast Inference from Transformers via Speculative Decoding. ICML. https://arxiv.org/abs/2211.17192
15. Sun, X., Ge, T., Wei, F., Wang, H. (2021). Instantaneous Grammatical Error Correction with Shallow Aggressive Decoding. ACL. https://arxiv.org/abs/2106.04970
16. Yang, N. et al. (2023). Inference with Reference: Lossless Acceleration of Large Language Models. arXiv. https://arxiv.org/abs/2304.04487
17. Saxena, A. Prompt Lookup Decoding. GitHub. https://github.com/apoorvumang/prompt-lookup-decoding
18. llama.cpp — Speculative decoding 문서. https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md
19. vLLM — N-Gram speculative decoding 문서. https://docs.vllm.ai/en/latest/features/speculative_decoding/n_gram.html
20. Ollama Blog (2026-06-29). Faster Gemma 4 on MLX with multi-token prediction. https://ollama.com/blog/faster-gemma-4-mlx-mtp
