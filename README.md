# DLP(민감정보/유해정보) 필터링 API

Rocky Linux 9.5 & Python 3.11.9 환경에서 동작하는 오픈소스 기반 DLP(Digital Loss Prevention) API  
- 생성형 AI(GPT) 기반 변형 복원  
- 정규식 기반 1차 필터  
- NER/PII 탐지(Presidio, HuggingFace)  
- 유해/욕설 탐지(KcBERT 등)  
- FastAPI 기반 경량 REST API 제공

---

## 🚀 주요 기능

- **한글 자모/키보드 변환/영문 오타 등 정규화(LLM 기반)**
- **Presidio 기반 개인정보/민감정보 탐지 및 마스킹**
  - 이름, 이메일, 전화번호, 주민번호, 신용카드번호 등
  - 한국어 특화 패턴 (주민등록번호, 한국 전화번호, 우편번호)
  - 정확한 위치 탐지 및 안전한 마스킹
- **전화번호/주민번호/이메일/계좌번호 등 민감정보 정규식 차단**
- **NER/PII(고유명사/개인정보) 탐지**
- **욕설/유해 발언 탐지**
- **API 기반 실시간 처리**

---

## 📂 프로젝트 구조
```
dlp_api/
├── app/
│ ├── main.py              # FastAPI 엔트리포인트
│ ├── normalize.py          # LLM 활용 텍스트 정규화
│ ├── pii_ner.py           # Presidio 기반 개인정보 탐지 및 마스킹
│ └── toxic_filter.py      # 유해/욕설 탐지 (KoBERT)
├── requirements.txt        # 의존성 패키지
├── README.md              # 프로젝트 문서
└── env.example            # 환경변수 예시
```


---

## 📅 개발 로드맵

### 1. 요구사항 및 기술 스택 선정
- 전체 기능 목록 및 데이터 흐름 설계
- LLM API 연동방식 사전 테스트
- Python, Linux, 주요 패키지 버전 확정

### 2. 아키텍처 설계
- 입력 → 정규화(LLM) → 1차 필터(re) → NER/PII → 욕설 → 결과 반환 파이프라인 정의

### 3. 정규화(변형 복원)
- GPT 등 LLM API로 자모/키보드 변형 및 영문 오타 복원
- 케이스별 테스트 데이터셋 구축

### 4. 1차 정규식 기반 필터
- 전화번호, 주민번호, 이메일, 계좌번호 등 정규식 패턴 작성 및 필터 함수 개발

### 5. NER/PII 탐지 ✅
- **Presidio 기반 개인정보 탐지 및 마스킹 구현 완료**
  - 한국어 특화 커스텀 패턴 (주민등록번호, 전화번호, 우편번호)
  - 정확한 위치 탐지 및 안전한 마스킹 기능
  - 배치 처리 및 통계 기능
- HuggingFace `klue/ner` 등 추가 테스트

### 6. 욕설/유해 발언 필터
- `beomi/KcBERT-toxic` 등 경량 한국어 Toxic 모델 연동
- 정확도 및 속도 평가

### 7. API 서버 구축 ✅
- **FastAPI로 RESTful 엔드포인트 구현 완료**
  - `/normalize` - 텍스트 정규화
  - `/normalize_detect` - 정규화 후 유해성 탐지
  - `/pii/detect` - 개인정보 탐지 및 마스킹
  - `/pii/batch` - 배치 개인정보 탐지
  - `/pii/filter` - 민감정보 필터링
  - `/pii/entities` - 지원 엔티티 조회
  - `/pii/config` - 설정 정보 조회
- 운영/배포 자동화 스크립트(Docker 등) 작성

### 8. 통합/최적화/테스트
- 전체 파이프라인 통합 및 대용량 성능 테스트
- 유닛/통합 테스트, 예외처리, 모니터링 추가

### 9. 문서화 및 배포
- API 명세(Swagger/OpenAPI), 설치/사용법 문서 작성
- 예제 코드 및 샘플 데이터 제공

---

## 🔧 사용 기술 및 오픈소스

- **Python 3.11.9**
- **FastAPI**
- **OpenAI, Azure, 기타 GPT API**
- **Presidio** (https://microsoft.github.io/presidio/)
  - 한국어 최적화 설정
  - 커스텀 패턴 지원
  - 경고 메시지 최소화
- **HuggingFace Transformers**
  - `klue/ner`
  - `beomi/KcBERT-toxic`
- **re** (파이썬 내장 정규식)
- (필요시) Docker, systemd, pytest 등

---

## 🆕 최근 개선사항

### v1.1.0 - 한국어 최적화 및 성능 개선
- **한국어 전용 설정 구성**: 불필요한 영어 인식기 제거로 경고 메시지 최소화
- **엔티티 매핑 최적화**: 한국어 NER 모델의 엔티티들을 Presidio 엔티티로 적절히 매핑
- **설정 파일 추가**: `config.py`를 통한 중앙화된 설정 관리
- **환경변수 지원**: `.env` 파일을 통한 런타임 설정 변경
- **성능 최적화**: 불필요한 경고 제거 및 로깅 개선

### 주요 변경사항
- 한국어 환경에 최적화된 Presidio 설정
- OG, QT, DT, LC 등 불필요한 엔티티 제거
- 한국어 지원 인식기만 선택적으로 로드
- 설정 파일을 통한 중앙화된 관리
- 환경변수를 통한 런타임 설정 변경 지원

---

## 💡 기여/문의

- 신규 기능 제안, 오류 제보, 커스텀 모델 적용 요청 환영!
- 단계별 상세 코드/구현 방법은 [이슈] 또는 [PR]로 요청해주세요.

---

## ⚡️ 빠른 시작

### 1. 환경 설정
```bash
# Python 가상환경 생성
python -m venv dlp_env
source dlp_env/bin/activate  # Linux/Mac
# 또는
dlp_env\Scripts\activate     # Windows

# 의존성 설치
pip install -r requirements.txt

# 한국어 spaCy 모델 설치
python -m spacy download ko_core_news_sm

# 환경변수 설정 (선택사항)
cp env.example .env
# .env 파일을 편집하여 필요한 설정을 변경
```

### 2. 서버 실행
```bash
cd app
python main.py
```

### 3. API 사용 예시

#### 개인정보 탐지 및 마스킹
```bash
curl -X POST "http://localhost:8000/pii/detect" \
  -H "Content-Type: application/json" \
  -d '{
    "text": "안녕하세요, 저는 홍길동입니다. 연락처는 010-1234-5678이고 이메일은 hong@example.com입니다.",
    "threshold": 0.5
  }'
```

#### 배치 개인정보 탐지
```bash
curl -X POST "http://localhost:8000/pii/batch" \
  -H "Content-Type: application/json" \
  -d '{
    "texts": [
      "주민등록번호는 123456-1234567입니다.",
      "신용카드 번호는 1234-5678-9012-3456입니다.",
      "이것은 일반적인 문장입니다."
    ],
    "threshold": 0.5
  }'
```

#### 지원 엔티티 조회
```bash
curl -X GET "http://localhost:8000/pii/entities"
```

### 4. 설정 옵션

환경변수를 통해 DLP API의 동작을 커스터마이즈할 수 있습니다:

```bash
# 언어 설정 (기본값: ko)
DLP_LANGUAGE=ko

# 탐지 임계값 (0.0 ~ 1.0, 기본값: 0.5)
DLP_THRESHOLD=0.5

# 커스텀 패턴 사용 여부 (기본값: true)
DLP_ENABLE_CUSTOM_PATTERNS=true

# 로깅 활성화 여부 (기본값: true)
DLP_ENABLE_LOGGING=true

# 로그 레벨 (기본값: INFO)
DLP_LOG_LEVEL=INFO
```

### 5. 응답 예시
```json
{
  "original_text": "안녕하세요, 저는 홍길동입니다. 연락처는 010-1234-5678입니다.",
  "masked_text": "안녕하세요, 저는 ***입니다. 연락처는 ***-****-****입니다.",
  "total_entities": 2,
  "confidence_score": 0.95,
  "is_sensitive": true,
  "entities": [
    {
      "entity_type": "PERSON",
      "start": 12,
      "end": 15,
      "score": 0.95,
      "text": "홍길동",
      "masked_text": "***"
    },
    {
      "entity_type": "PHONE_NUMBER",
      "start": 25,
      "end": 36,
      "score": 0.92,
      "text": "010-1234-5678",
      "masked_text": "***-****-****"
    }
  ],
  "success": true
}
```

