import logging
from typing import List, Tuple
from dataclasses import dataclass
from dotenv import load_dotenv
import re

# Presidio 관련 import
from presidio_analyzer import AnalyzerEngine
from presidio_analyzer import Pattern, PatternRecognizer
from presidio_anonymizer import AnonymizerEngine

# 설정 파일 import
from config import get_korean_custom_patterns

# .env 파일 로드
load_dotenv()

# 로깅 설정
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class PIIEntity:
    """개인정보 엔티티 정보"""
    entity_type: str
    start: int
    end: int
    score: float
    text: str
    masked_text: str = ""

@dataclass
class PIIAnalysisResult:
    """개인정보 분석 결과"""
    original_text: str
    masked_text: str
    entities: List[PIIEntity]
    total_entities: int
    confidence_score: float
    is_sensitive: bool
    masked_parts: List[dict]  # 마스킹된 부분 정보
    masked_parts_text: str  # 마스킹된 부분들만 연결한 텍스트


class PresidioPIIFilterNoName:
    """Presidio를 이용한 개인정보/민감정보 탐지 및 마스킹 클래스 (이름 제외)"""
    
    def __init__(self, 
                 language: str = "ko",
                 threshold: float = 0.9,  # 임계값을 높여서 더 확실한 것만 탐지
                 enable_custom_patterns: bool = True):
        """PresidioPIIFilterNoName 초기화"""
        self.language = language
        self.threshold = threshold
        self.enable_custom_patterns = enable_custom_patterns
        
        # Presidio 엔진 초기화
        self._initialize_presidio_engines()
        
        # 커스텀 패턴 추가
        if enable_custom_patterns:
            self._add_custom_patterns()
        
        logger.info(f"PresidioPIIFilterNoName 초기화 완료 (언어: {language}, 임계값: {threshold})")
    
    def _initialize_presidio_engines(self):
        """Presidio 분석기와 익명화 엔진을 초기화합니다."""
        try:
            # 기본 분석기 엔진 생성
            self.analyzer = AnalyzerEngine()
            
            # 익명화 엔진 생성
            self.anonymizer = AnonymizerEngine()
            
            # 불필요한 recognizer 제거 (한국어에서 사용하지 않는 언어들)
            self._cleanup_registry()
            
            logger.info("Presidio 엔진 초기화 완료 (한국어 최적화)")
            
        except Exception as e:
            logger.error(f"Presidio 엔진 초기화 실패: {e}")
            # fallback: 기본 설정으로 초기화
            self.analyzer = AnalyzerEngine()
            self.anonymizer = AnonymizerEngine()
            logger.info("기본 설정으로 Presidio 엔진 초기화")
    
    def _cleanup_registry(self):
        """레지스트리에서 불필요한 recognizer를 제거합니다."""
        try:
            # 한국어에서 불필요한 언어의 recognizer 제거
            languages_to_remove = ['es', 'it', 'pl']
            recognizers_to_remove = []
            
            # 현재 레지스트리의 모든 recognizer 확인
            all_recognizers = list(self.analyzer.registry.get_recognizers())
            
            for recognizer in all_recognizers:
                if hasattr(recognizer, 'supported_language'):
                    if recognizer.supported_language in languages_to_remove:
                        recognizers_to_remove.append(recognizer)
            
            # DATE_TIME recognizer도 제거 (전화번호와 충돌 방지)
            for recognizer in all_recognizers:
                if hasattr(recognizer, '__class__') and 'DateRecognizer' in recognizer.__class__.__name__:
                    recognizers_to_remove.append(recognizer)
            
            # 제거할 recognizer들을 레지스트리에서 삭제
            removed_count = 0
            for recognizer in recognizers_to_remove:
                try:
                    self.analyzer.registry.remove_recognizer(recognizer)
                    removed_count += 1
                except Exception as e:
                    logger.debug(f"recognizer 제거 실패: {e}")
            
            logger.info(f"레지스트리 정리 완료: {removed_count}개 recognizer 제거")
            
        except Exception as e:
            logger.debug(f"레지스트리 정리 중 오류: {e}")
    
    def _add_custom_patterns(self):
        """한국어 특화 커스텀 패턴을 추가합니다."""
        try:
            custom_patterns = get_korean_custom_patterns()
            
            for pattern_name, pattern_config in custom_patterns.items():
                # 이름 패턴은 제외
                if pattern_name == "korean_name":
                    continue
                    
                pattern = Pattern(
                    name=pattern_config["name"],
                    regex=pattern_config["regex"],
                    score=pattern_config["score"]
                )
                
                recognizer = PatternRecognizer(
                    supported_language="en",
                    supported_entity=pattern_config["entity"],
                    patterns=[pattern]
                )
                
                self.analyzer.registry.add_recognizer(recognizer)
            
            logger.info(f"한국어 커스텀 패턴 {len(custom_patterns)-1}개 추가 완료 (이름 제외)")
            
        except Exception as e:
            logger.error(f"커스텀 패턴 추가 실패: {e}")
    
    def detect_pii(self, text: str) -> tuple[List[PIIEntity], List[dict]]:
        """텍스트에서 개인정보를 탐지합니다.
        
        Returns:
            tuple: (탐지된 엔티티 리스트, 마스킹된 부분 정보 리스트)
        """
        if not text or not text.strip():
            return [], []
        
        try:
            # Presidio 분석 수행
            analyzer_results = self.analyzer.analyze(
                text=text,
                language="en",
                entities=None,
                score_threshold=self.threshold
            )
            
            # 결과를 PIIEntity로 변환
            entities = []
            masked_parts = []  # 마스킹된 부분 정보 수집
            logger.info(f"Presidio 분석 결과: {len(analyzer_results)}개 발견")
            for result in analyzer_results:
                detected_text = text[result.start:result.end]
                logger.info(f"Presidio 감지: '{detected_text}' (타입: {result.entity_type}, 점수: {result.score:.2f})")
                
                # PERSON 엔티티는 제외 (이름 탐지 안함)
                if result.entity_type == "PERSON":
                    continue
                
                # KR_LANDLINE 엔티티는 제외 (일반 전화번호는 마스킹하지 않음)
                if result.entity_type == "KR_LANDLINE":
                    continue
                
                # URL 엔티티 중 도메인만 있는 경우는 제외
                if result.entity_type == "URL" and "." in detected_text and "@" not in detected_text:
                    email_context = text[max(0, result.start-20):result.end+20]
                    if "@" in email_context:
                        continue
                
                # 추가 필터링: 일반적인 한국어 단어들 제외
                if self._is_common_korean_word(detected_text):
                    continue
                
                # 추가 검증: 특정 단어들은 무조건 제외
                excluded_words = {
                    "센터", "센타", "데이터", "시스템", "서비스", "플랫폼", "노트북",
                    "처리", "관리", "운영", "제공", "지원", "활용", "이용", "사용",
                    "구현", "적용", "도입", "설치", "배치", "구축", "개선", "향상",
                    "발전", "혁신", "전환", "변화", "확대", "확산", "강화", "증대",
                    "기술", "기능", "성능", "효율", "효과", "결과", "성과", "실적",
                    "정보", "자료", "내용", "내역", "기록", "문서", "파일", "자료",
                    "국민", "시민", "주민", "사용자", "고객", "이용자", "대상", "대상자",
                    "기관", "부서", "팀", "조직", "그룹", "네트워크", "커뮤니티", "협회",
                    "단체", "기업", "회사", "법인", "조합", "연합", "연맹", "공공기관",
                    "정부", "국가", "지자체", "중앙부처", "부처", "청", "원", "위원회",
                    "정책", "제도", "법률", "규정", "기준", "가이드", "지침", "방침", "계획",
                    "전략", "방안", "대책", "조치", "지원", "육성", "촉진", "활성화", "확산",
                    "등", "및", "또는", "그리고", "하지만", "그러나", "따라서", "또한"
                }
                if detected_text in excluded_words:
                    logger.info(f"제외된 단어: '{detected_text}' (타입: {result.entity_type})")
                    continue
                
                # 중복 탐지 제거
                is_duplicate = False
                for existing_entity in entities[:]:
                    if (existing_entity.start <= result.start < existing_entity.end or 
                        existing_entity.start < result.end <= existing_entity.end):
                        if result.score > existing_entity.score:
                            entities.remove(existing_entity)
                        else:
                            is_duplicate = True
                        break
                
                if not is_duplicate:
                    entity = PIIEntity(
                        entity_type=result.entity_type,
                        start=result.start,
                        end=result.end,
                        score=result.score,
                        text=detected_text
                    )
                    entities.append(entity)
                    
                    # 마스킹된 부분 정보 수집
                    masked_parts.append({
                        "original_text": detected_text,
                        "entity_type": result.entity_type,
                        "start": result.start,
                        "end": result.end,
                        "score": result.score,
                        "masked_text": "***"  # 기본 마스킹
                    })
                    
                    logger.debug(f"Presidio 탐지: {result.entity_type} -> {detected_text} (점수: {result.score:.2f})")
            
            # 커스텀 패턴으로 추가 탐지
            custom_entities = self._detect_custom_patterns(text)
            entities.extend(custom_entities)
            
            # 커스텀 패턴에서도 마스킹된 부분 정보 수집
            for custom_entity in custom_entities:
                masked_parts.append({
                    "original_text": custom_entity.text,
                    "entity_type": custom_entity.entity_type,
                    "start": custom_entity.start,
                    "end": custom_entity.end,
                    "score": custom_entity.score,
                    "masked_text": "***"  # 기본 마스킹
                })
            
            # 중복 제거
            entities = self._remove_duplicates(entities)
            
            # 위치 기준으로 정렬
            entities.sort(key=lambda x: x.start)
            
            logger.info(f"개인정보 탐지 완료: {len(entities)}개 발견")
            return entities, masked_parts
            
        except Exception as e:
            logger.error(f"개인정보 탐지 중 오류 발생: {e}")
            return [], []
    
    def _detect_custom_patterns(self, text: str) -> List[PIIEntity]:
        """커스텀 패턴을 사용하여 추가 탐지를 수행합니다."""
        entities = []
        custom_patterns = get_korean_custom_patterns()
        
        for pattern_name, pattern_config in custom_patterns.items():
            # 이름 패턴은 제외
            if pattern_name == "korean_name":
                continue
                
            try:
                matches = re.finditer(pattern_config["regex"], text)
                
                for match in matches:
                    # 주민등록번호 패턴의 경우 유효성 검증
                    if pattern_name == "korean_rrn":
                        if not self._is_valid_korean_rrn(match.group()):
                            continue
                    
                    # 이메일 패턴은 Presidio에서 이미 탐지하므로 건너뛰기
                    if pattern_name in ["email_address"]:
                        continue
                    
                    # 우편번호 패턴은 제외 (개인 식별에 도움이 되지 않음)
                    if pattern_name == "korean_postal":
                        continue
                    
                    # 주소 패턴도 제외 (일반적인 주소는 개인정보가 아님)
                    if pattern_name == "korean_address":
                        continue
                    
                    # 일반 전화번호 패턴도 제외 (일반 전화번호는 마스킹하지 않음)
                    if pattern_name == "korean_landline":
                        continue
                    
                    detected_text = match.group()
                    
                    # 커스텀 패턴에서도 일반 단어 필터링 적용
                    if self._is_common_korean_word(detected_text):
                        logger.info(f"커스텀 패턴에서 제외된 단어: '{detected_text}' (패턴: {pattern_name})")
                        continue
                    
                    # 추가 검증: 특정 단어들은 무조건 제외
                    excluded_words = {
                        "센터", "센타", "데이터", "시스템", "서비스", "플랫폼", "노트북",
                        "처리", "관리", "운영", "제공", "지원", "활용", "이용", "사용",
                        "구현", "적용", "도입", "설치", "배치", "구축", "개선", "향상",
                        "발전", "혁신", "전환", "변화", "확대", "확산", "강화", "증대",
                        "기술", "기능", "성능", "효율", "효과", "결과", "성과", "실적",
                        "정보", "자료", "내용", "내역", "기록", "문서", "파일", "자료",
                        "국민", "시민", "주민", "사용자", "고객", "이용자", "대상", "대상자",
                        "기관", "부서", "팀", "조직", "그룹", "네트워크", "커뮤니티", "협회",
                        "단체", "기업", "회사", "법인", "조합", "연합", "연맹", "공공기관",
                        "정부", "국가", "지자체", "중앙부처", "부처", "청", "원", "위원회",
                        "정책", "제도", "법률", "규정", "기준", "가이드", "지침", "방침", "계획",
                        "전략", "방안", "대책", "조치", "지원", "육성", "촉진", "활성화", "확산",
                        "등", "및", "또는", "그리고", "하지만", "그러나", "따라서", "또한"
                    }
                    if detected_text in excluded_words:
                        logger.info(f"커스텀 패턴에서 제외된 단어: '{detected_text}' (패턴: {pattern_name})")
                        continue
                    
                    entity = PIIEntity(
                        entity_type=pattern_config["entity"],
                        start=match.start(),
                        end=match.end(),
                        score=pattern_config["score"],
                        text=detected_text
                    )
                    entities.append(entity)
                    logger.debug(f"커스텀 패턴 탐지: {pattern_name} -> {detected_text} (점수: {pattern_config['score']})")
                
            except Exception as e:
                logger.error(f"패턴 '{pattern_name}' 처리 중 오류: {e}")
        
        logger.info(f"커스텀 패턴 탐지 완료: {len(entities)}개 발견")
        return entities
    
    def _is_valid_korean_rrn(self, rrn: str) -> bool:
        """한국 주민등록번호가 유효한지 검증합니다."""
        try:
            rrn_clean = rrn.replace("-", "")
            
            if len(rrn_clean) != 13:
                return False
            
            if not rrn_clean.isdigit():
                return False
            
            month = int(rrn_clean[2:4])
            day = int(rrn_clean[4:6])
            
            if month < 1 or month > 12:
                return False
            
            if day < 1 or day > 31:
                return False
            
            gender_code = int(rrn_clean[6])
            if gender_code < 1 or gender_code > 4:
                return False
            
            return True
            
        except Exception as e:
            logger.debug(f"주민등록번호 검증 중 오류: {e}")
            return False
    
    def _is_common_korean_word(self, text: str) -> bool:
        """일반적인 한국어 단어인지 확인합니다."""
        # 일반적인 한국어 단어 목록 (개인정보가 아닌 것들)
        common_words = {
            # 업무/행정 관련
            "노트북", "처리", "중앙부처", "지자체", "부처", "기관", "시스템", "서비스",
            "업무", "행정", "협업", "활성화", "확산", "구현", "소프트웨어", "문서",
            "클라우드", "기반", "고도화", "추진", "설치", "인터넷", "브라우저", "작성",
            "메신저", "영상회의", "드라이브", "저장소", "협업도구", "통합", "연계",
            "환경변화", "대응", "변화관리", "전략", "마련", "보안성", "검토", "선제적",
            "보안대책", "적용", "지원", "국가정보원", "협조", "외부", "사용", "보안접속",
            "허용", "현장조사", "점검", "안전", "보건", "지역사회", "통합돌봄", "증대",
            "현장행정", "수요", "모바일", "행정기반", "수립", "사무실", "복귀", "현장",
            "행정처리", "완결", "업무", "확대", "공공", "민간", "다양한", "주체", "정보공유",
            "대형컴퓨터", "분산처리", "클라우드", "이어지는", "컴퓨팅", "패러다임", "전환",
            "대표하는", "기술", "산업", "자원", "공유", "유연한", "활용", "인프라", "플랫폼",
            "현재", "안보", "수사", "개인정보영향평가", "대상", "정보", "내부시스템", "민간",
            "이용", "제외", "개선", "전체", "허용", "내부", "업무시스템", "관계부처", "협의",
            "거쳐", "개방형", "전자정부", "플랫폼", "구축", "착수", "국가정보자원관리원",
            "대구센터", "우선", "대전", "광주센터", "확산", "활용한", "응용서비스", "손쉽게",
            "개발", "실행", "오픈소스", "공유",
            
            # 새로 추가된 일반 단어들
            "대국민", "서비스", "향상", "데이터", "막힘없이", "연계", "활용하고", "수요에",
            "따라", "정보시스템", "자원을", "유연한", "활용이", "가능", "사무실", "중심",
            "민원처리", "벗어나", "국민의", "목소리에", "민감하게", "반응하고", "환경",
            "복지", "증대되는", "현장행정", "수요에", "능동적으로", "대처", "오픈소스",
            "중심의", "디지털정부", "생태계", "공공시장", "수요를", "바탕으로", "첨단",
            "디지털", "산업의", "혁신", "가속화", "글로벌", "도약", "전기", "마련",
            "오픈", "API를", "통한", "데이터", "공공서비스", "제공", "마이데이터", "활성화",
            "오픈소스", "클라우드", "플랫폼", "등을", "중심으로", "국내", "SW산업", "혁신",
            "생태계가", "크게", "활성화될", "것으로", "기대", "장기적으로", "정부의",
            "디지털", "전환이", "적극", "추진되어", "스마트시티", "등", "도시행정", "전반의",
            "혁신으로", "파급되는", "경우", "막대한", "경제효과", "예상", "국내", "공공",
            "도시분야", "디지털", "혁신으로", "파급효과", "일자리", "증가", "중앙정부",
            "지자체", "공공기관이", "제공하는", "각종", "급부적", "서비스를", "체계적으로",
            "파악", "분류하여", "DB화", "공공서비스", "DB를", "e나라돔", "e호조", "에듀파인",
            "등", "각종", "재정정보시스템과", "연계하여", "일관성", "확보", "행복e음",
            "건강보험", "가족관계", "등", "각종", "자격확인시스템을", "연계", "현재", "종",
            "자신이", "받을", "수", "있는", "서비스의", "편리한", "검색", "확인을", "지원",
            "조건입력", "최소화", "까지", "하나의", "대화형", "인터페이스", "로", "각종",
            "맞춤형", "서비스를", "선제적으로", "추천", "안내받고", "결과확인까지", "할", "수",
            "있는", "AI", "기반의", "통합", "서비스", "환경", "구축", "착수", "PC", "스마트폰",
            "AI스피커", "등", "다양한", "기기에서", "인공지능", "기반의", "채팅", "및",
            "음성", "대화", "지원", "출생", "사망", "결혼", "등", "생애주기", "상의", "주요",
            "이벤트에", "따른", "일련의", "서비스", "부처별", "지자체별", "를", "한", "번에",
            "안내받고", "신청할", "있도록", "패키지화", "현재", "행복출산", "원스톱서비스",
            "영유아단계", "안심상속", "원스톱서비스", "어르신", "단계",
            
            # 일반적인 단어들
            "최종적으로", "외부", "반출", "현장", "중심", "원격", "선도부처", "타부처",
            "스마트", "환경", "소프트웨어적으로", "뒷받침할", "문서처리", "협업서비스",
            "별도의", "설치", "없이", "인터넷브라우저로", "문서를", "작성", "클라우드기반",
            "웹", "오피스를", "도입하고", "메신저", "영상회의", "드라이브", "문서저장소",
            "등", "각종", "협업도구를", "통합", "연계", "급격한", "환경변화에", "대응한",
            "변화관리전략을", "마련하고", "면밀한", "보안성", "검토를", "통해", "선제적",
            "보안대책", "적용", "지원", "국가정보원", "협조", "기관", "외부에서", "사용시",
            "보안접속", "적용", "클라우드에서만", "문서", "작성", "및", "저장", "허용",
            "현장조사", "점검", "안전", "보건", "지역사회", "통합돌봄", "등", "증대되는",
            "현장행정", "수요에", "대응한", "모바일", "행정기반", "고도화", "전략", "수립",
            "사무실", "복귀없이", "현장에서", "행정처리를", "완결할", "수", "있는", "업무를",
            "확대하고", "공공", "민간의", "다양한", "서비스", "주체", "간의", "정보공유",
            "및", "협업을", "지원", "대형컴퓨터", "분산처리", "클라우드로", "이어지는",
            "컴퓨팅", "패러다임의", "전환을", "대표하는", "기술", "산업으로", "자원", "공유를",
            "통해", "유연한", "활용을", "지원", "인프라", "플랫폼", "서비스로", "구분",
            "현재", "안보", "수사", "개인정보영향평가", "대상", "정보", "중앙부처", "지자체의",
            "내부시스템은", "민간", "클라우드", "이용", "제외", "개선", "안보", "수사",
            "내부시스템을", "제외한", "전체", "시스템을", "대상으로", "민간", "클라우드",
            "이용", "허용", "내부", "업무시스템", "등도", "관계부처", "협의를", "거쳐",
            "민간", "클라우드", "이용", "허용", "개방형", "전자정부", "클라우드", "플랫폼",
            "구축", "착수", "국가정보자원관리원", "대구센터에", "우선", "적용", "대전",
            "광주센터로", "확산", "활용한", "응용서비스를", "클라우드", "기반으로", "손쉽게",
            "개발", "실행하고", "오픈소스로", "공유"
        }
        
        # 정확히 일치하는 단어가 있는지 확인
        if text in common_words:
            return True
        
        # 부분 일치도 확인 (긴 단어의 일부인 경우)
        for word in common_words:
            if len(word) > 3 and word in text:
                return True
        
        return False
    
    def _is_address_related(self, text: str, full_text: str, start: int, end: int) -> bool:
        """주소 관련 컨텍스트인지 확인합니다."""
        # 주소 관련 키워드
        address_keywords = [
            "주소", "주소는", "주소:", "배송주소", "배송주소:", "거주지", "거주지:", 
            "살고", "거주", "위치", "위치:", "장소", "장소:", "도로명", "지번",
            "시", "군", "구", "동", "로", "길", "번지", "아파트", "빌라", "오피스텔"
        ]
        
        # 컨텍스트 추출 (앞뒤 50자)
        context_start = max(0, start - 50)
        context_end = min(len(full_text), end + 50)
        context = full_text[context_start:context_end]
        
        # 주소 관련 키워드가 컨텍스트에 있는지 확인
        for keyword in address_keywords:
            if keyword in context:
                return True
        
        # 실제 주소 패턴이 있는지 확인 (시/군/구 + 동/로/길)
        address_pattern = r'[가-힣]+(?:시|군|구)\s*[가-힣]+(?:동|로|길)'
        if re.search(address_pattern, context):
            return True
        
        return False
    
    def _is_general_korean_noun(self, text: str) -> bool:
        """일반적인 한국어 명사인지 확인합니다."""
        # 한국어 일반 명사 목록 (위치/장소가 아닌 것들)
        general_nouns = {
            # 정책/제도 관련
            "정책", "제도", "방안", "계획", "프로그램", "사업", "과제", "프로젝트",
            "시스템", "서비스", "플랫폼", "인프라", "환경", "생태계", "네트워크",
            
            # 기술/IT 관련
            "기술", "기능", "성능", "효율", "효과", "결과", "성과", "개선", "향상",
            "혁신", "변화", "전환", "발전", "진화", "도약", "성장", "확장", "확산",
            
            # 업무/관리 관련
            "업무", "관리", "운영", "처리", "실행", "구현", "적용", "활용", "활성화",
            "통합", "연계", "협력", "협업", "지원", "제공", "서비스", "솔루션",
            
            # 조직/기관 관련
            "조직", "기관", "부서", "팀", "그룹", "네트워크", "커뮤니티", "협회",
            "단체", "기업", "회사", "법인", "조합", "연합", "연맹",
            
            # 일반적인 개념
            "개념", "이론", "원리", "방법", "방식", "절차", "과정", "단계", "단계별",
            "수준", "단계", "차원", "측면", "영역", "범위", "범위", "영역", "분야",
            "부문", "부분", "요소", "구성요소", "구성", "구조", "체계", "체제",
            
            # 행동/활동 관련
            "활동", "행동", "행위", "조치", "대응", "대처", "처리", "해결", "완료",
            "달성", "실현", "구현", "적용", "활용", "운용", "관리", "운영",
            
            # 결과/효과 관련
            "결과", "효과", "성과", "성과", "성과", "성과", "성과", "성과", "성과",
            "영향", "파급효과", "기대효과", "기대효과", "기대효과", "기대효과",
            
            # 시간/기간 관련
            "기간", "시기", "시점", "단계", "단계별", "단계별", "단계별", "단계별",
            "단계별", "단계별", "단계별", "단계별", "단계별", "단계별", "단계별",
            
            # 일반적인 단어들
            "안내", "추천", "선택", "결정", "판단", "평가", "분석", "검토", "검증",
            "확인", "점검", "모니터링", "관찰", "조사", "연구", "개발", "설계",
            "구축", "설치", "배치", "등", "및", "또는", "그리고", "하지만", "그러나",
            "따라서", "또한", "또는", "그리고", "하지만", "그러나", "따라서", "또한",
            
            # 추가 일반 단어들
            "센터", "센타", "중심", "핵심", "전담", "담당", "관리", "운영", "처리",
            "제공", "지원", "협력", "협업", "연계", "통합", "연결", "결합", "조합",
            "활용", "이용", "사용", "운용", "운영", "관리", "처리", "수행", "실행",
            "구현", "적용", "도입", "설치", "배치", "구축", "건설", "조성", "형성",
            "개선", "향상", "발전", "진화", "성장", "확대", "확산", "강화", "증대",
            "혁신", "전환", "변화", "개편", "재편", "조정", "수정", "보완", "개선",
            "플랫폼", "시스템", "서비스", "솔루션", "도구", "수단", "방법", "기법",
            "기술", "기능", "성능", "효율", "효과", "결과", "성과", "실적", "성취",
            "데이터", "정보", "자료", "내용", "내역", "기록", "문서", "파일", "자료",
            "국민", "시민", "주민", "사용자", "고객", "이용자", "대상", "대상자",
            "기관", "부서", "팀", "조직", "그룹", "네트워크", "커뮤니티", "협회",
            "단체", "기업", "회사", "법인", "조합", "연합", "연맹", "공공기관",
            "정부", "국가", "지자체", "중앙부처", "부처", "청", "원", "위원회",
            "정책", "제도", "법률", "규정", "기준", "가이드", "지침", "방침", "계획",
            "전략", "방안", "대책", "조치", "지원", "육성", "촉진", "활성화", "확산"
        }
        
        # 정확히 일치하는 단어가 있는지 확인
        if text in general_nouns:
            return True
        
        # 부분 일치도 확인 (긴 단어의 일부인 경우)
        for word in general_nouns:
            if len(word) > 2 and word in text:
                return True
        
        return False
    
    def _remove_duplicates(self, entities: List[PIIEntity]) -> List[PIIEntity]:
        """중복된 엔티티를 제거합니다."""
        if not entities:
            return entities
        
        sorted_entities = sorted(entities, key=lambda x: (x.start, -x.score))
        
        unique_entities = []
        for entity in sorted_entities:
            is_duplicate = False
            
            for existing_entity in unique_entities:
                if (entity.start == existing_entity.start and 
                    entity.end == existing_entity.end):
                    if entity.score > existing_entity.score:
                        unique_entities.remove(existing_entity)
                        unique_entities.append(entity)
                    is_duplicate = True
                    break
                
                elif (entity.start < existing_entity.end and 
                      entity.end > existing_entity.start):
                    if entity.score > existing_entity.score:
                        unique_entities.remove(existing_entity)
                        unique_entities.append(entity)
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                unique_entities.append(entity)
        
        return unique_entities
    
    def mask_pii(self, text: str, entities: List[PIIEntity]) -> Tuple[str, List[PIIEntity]]:
        """탐지된 개인정보를 마스킹합니다."""
        if not entities:
            return text, []
        
        try:
            sorted_entities = sorted(entities, key=lambda x: x.start, reverse=True)
            
            masked_text = text
            updated_entities = []
            
            for entity in sorted_entities:
                masked_value = self._get_masked_value(entity.text, entity.entity_type)
                masked_text = masked_text[:entity.start] + masked_value + masked_text[entity.end:]
                entity.masked_text = masked_value
                updated_entities.append(entity)
            
            updated_entities.sort(key=lambda x: x.start)
            
            logger.info(f"개인정보 마스킹 완료: {len(entities)}개 마스킹")
            return masked_text, updated_entities
            
        except Exception as e:
            logger.error(f"개인정보 마스킹 중 오류 발생: {e}")
            return text, entities
    
    def _get_masked_value(self, text: str, entity_type: str) -> str:
        """엔티티 타입에 따른 마스킹 값을 반환합니다."""
        if entity_type == "EMAIL_ADDRESS":
            if "@" in text:
                username, domain = text.split("@", 1)
                if "." in domain:
                    domain_name, extension = domain.rsplit(".", 1)
                    masked_username = username[0] + "*" * (len(username) - 1) if len(username) > 1 else "*"
                    masked_domain = domain_name[0] + "*" * (len(domain_name) - 1) if len(domain_name) > 1 else "*"
                    return f"{masked_username}@{masked_domain}.{extension}"
                else:
                    masked_username = username[0] + "*" * (len(username) - 1) if len(username) > 1 else "*"
                    masked_domain = domain[0] + "*" * (len(domain) - 1) if len(domain) > 1 else "*"
                    return f"{masked_username}@{masked_domain}"
            else:
                return "*" * len(text)
        
        elif entity_type in ["PHONE_NUMBER", "KR_PHONE"]:
            # 조사 제거 (이고, 입니다 등)
            clean_phone = re.sub(r'(이고|입니다|이고요|입니다요)$', '', text)
            
            # 핸드폰 번호만 마스킹 (010, 011, 016, 017, 018, 019)
            if "-" in clean_phone:
                parts = clean_phone.split("-")
                if len(parts) >= 2:
                    area_code = parts[0]
                    # 핸드폰 번호인지 확인
                    if area_code in ["010", "011", "016", "017", "018", "019"]:
                        if len(parts) >= 3:
                            return f"{parts[0]}-****-****"
                        elif len(parts) == 2:
                            return f"{parts[0]}-****"
                    else:
                        # 일반 전화번호는 마스킹하지 않음
                        return clean_phone
            else:
                # 하이픈이 없는 경우 처리
                if len(clean_phone) == 11 and clean_phone.isdigit() and clean_phone.startswith('01'):
                    # 11자리 핸드폰 번호 (예: 01049224091 -> 010********)
                    area_code = clean_phone[:3]
                    if area_code in ["010", "011", "016", "017", "018", "019"]:
                        return f"{clean_phone[:3]}{'*' * (len(clean_phone) - 3)}"
                    else:
                        return clean_phone
                elif len(clean_phone) == 10 and clean_phone.isdigit():
                    # 10자리 핸드폰 번호 (예: 0112345678 -> 011*******)
                    area_code = clean_phone[:3]
                    if area_code in ["010", "011", "016", "017", "018", "019"]:
                        return f"{clean_phone[:3]}{'*' * (len(clean_phone) - 3)}"
                    else:
                        return clean_phone
                else:
                    # 기타 경우
                    return "*" * len(clean_phone)
        
        elif entity_type == "KR_LANDLINE":
            # 조사 제거 (이고, 입니다 등)
            clean_phone = re.sub(r'(이고|입니다|이고요|입니다요)$', '', text)
            
            if "-" in clean_phone:
                parts = clean_phone.split("-")
                if len(parts) >= 3:
                    # 지역번호-****-**** (예: 02-2201-4492 -> 02-****-****)
                    return f"{parts[0]}-****-****"
                elif len(parts) == 2:
                    # 지역번호-**** (예: 02-12345678 -> 02-****)
                    return f"{parts[0]}-****"
            else:
                # 하이픈이 없는 경우 처리
                if len(clean_phone) >= 9 and clean_phone.isdigit():
                    if clean_phone.startswith('02'):
                        # 서울 지역번호 (02로 시작, 2자리)
                        return f"{clean_phone[:2]}{'*' * (len(clean_phone) - 2)}"
                    elif clean_phone.startswith('0'):
                        # 기타 지역번호 (3자리)
                        return f"{clean_phone[:3]}{'*' * (len(clean_phone) - 3)}"
                    else:
                        return "*" * len(clean_phone)
                else:
                    return "*" * len(clean_phone)
        
        elif entity_type == "KR_RRN":
            if "-" in text:
                parts = text.split("-")
                if len(parts) == 2:
                    return f"{parts[0]}-*******"
            return "*" * len(text)
        
        elif entity_type == "KR_POSTAL":
            if "-" in text:
                return "***-***"
            return "*" * len(text)
        
        elif entity_type in ["CREDIT_CARD", "KR_CREDIT_CARD"]:
            # 신용카드번호 마스킹 (처음 4자리와 마지막 4자리만 표시)
            clean_card = re.sub(r'[-\s]', '', text)
            if len(clean_card) >= 13:
                visible_start = clean_card[:4]
                visible_end = clean_card[-4:]
                masked_middle = "*" * (len(clean_card) - 8)
                
                if "-" in text:
                    # 하이픈 형태로 마스킹
                    return f"{visible_start}-****-****-{visible_end}"
                elif " " in text:
                    # 공백 형태로 마스킹
                    return f"{visible_start} **** **** {visible_end}"
                else:
                    # 연속 숫자 형태로 마스킹
                    return visible_start + masked_middle + visible_end
            return "*" * len(text)
        
        elif entity_type == "KR_BANK_ACCOUNT":
            # 은행계좌번호 마스킹 (은행명은 유지, 계좌번호만 마스킹)
            bank_pattern = r'(국민은행|우리은행|신한은행|하나은행|농협|기업은행|외환은행|시중은행|새마을금고|신협|우체국|카카오뱅크|토스뱅크|케이뱅크)'
            match = re.search(bank_pattern, text)
            if match:
                bank_name = match.group(1)
                account_part = text[match.end():].strip()
                return f"{bank_name} ***-**-******"
            return "*" * len(text)
        
        elif entity_type == "KR_PASSPORT":
            # 여권번호 마스킹 (알파벳 부분은 유지, 숫자 부분만 마스킹)
            if len(text) >= 8:
                alpha_part = ""
                for char in text:
                    if char.isalpha():
                        alpha_part += char
                    else:
                        break
                return alpha_part + "*" * (len(text) - len(alpha_part))
            return "*" * len(text)
        
        elif entity_type == "KR_DRIVER_LICENSE":
            # 운전면허번호 마스킹
            region_pattern = r'^(서울|부산|대구|인천|광주|대전|울산|세종|경기|강원|충북|충남|전북|전남|경북|경남|제주)\s*'
            match = re.match(region_pattern, text)
            if match:
                region = match.group(1)
                license_part = text[match.end():]
                return f"{region} **-**-******-**"
            else:
                # 지역명이 없는 경우
                return "**-**-******-**"
        
        elif entity_type == "KR_HEALTH_INSURANCE":
            # 건강보험번호 마스킹
            number_match = re.search(r'\d{6}[-]?\d{7}', text)
            if number_match:
                number = number_match.group()
                if "-" in number:
                    masked_number = "******-*******"
                else:
                    masked_number = "*" * len(number)
                return text.replace(number, masked_number)
            return "*" * len(text)
        
        elif entity_type == "KR_ADDRESS":
            # 주소 마스킹 (시/군/구까지만 유지하고 나머지는 마스킹)
            # "배송주소:" 같은 라벨 부분을 찾아서 유지
            label_match = re.match(r'^([^:]*:)\s*', text)
            label = label_match.group(1) if label_match else ""
            
            # 라벨을 제외한 주소 부분
            address_text = text[len(label):].strip() if label else text
            
            # 쉼표로 주소와 우편번호 분리
            if ',' in address_text:
                address_part, postal_part = address_text.split(',', 1)
                address_part = address_part.strip()
                postal_part = postal_part.strip()
                
                # 주소에서 시/군/구까지만 유지
                city_match = re.search(r'([가-힣]+시|[가-힣]+군|[가-힣]+구)', address_part)
                if city_match:
                    city = city_match.group(1)
                    # 우편번호 부분은 그대로 유지
                    return f"{label}{city} ***, {postal_part}"
                else:
                    # 우편번호 부분은 그대로 유지
                    return f"{label}***, {postal_part}"
            else:
                # 쉼표가 없는 경우
                city_match = re.search(r'([가-힣]+시|[가-힣]+군|[가-힣]+구)', address_text)
                if city_match:
                    city = city_match.group(1)
                    return f"{label}{city} ***"
                else:
                    return f"{label}***"
        
        else:
            if len(text) > 4:
                return text[:-4] + "*" * 4
            else:
                return "*" * len(text)
    
    def _mask_entity_text(self, text: str, entity_type: str) -> str:
        """엔티티 타입에 따라 텍스트를 마스킹합니다."""
        if not text:
            return text
        
        # 엔티티 타입별 마스킹 규칙
        if entity_type in ["KR_PHONE", "PHONE"]:
            # 핸드폰 번호만 마스킹 (010, 011, 016, 017, 018, 019)
            if "-" in text:
                parts = text.split("-")
                if len(parts) >= 2:
                    area_code = parts[0]
                    # 핸드폰 번호인지 확인
                    if area_code in ["010", "011", "016", "017", "018", "019"]:
                        if len(parts) >= 3:
                            return f"{parts[0]}-{'*' * len(parts[1])}-{'*' * len(parts[2])}"
                        elif len(parts) == 2:
                            return f"{parts[0]}-{'*' * len(parts[1])}"
                    else:
                        # 일반 전화번호는 마스킹하지 않음
                        return text
            return "*" * len(text)
        
        elif entity_type == "KR_LANDLINE":
            # 일반 전화번호는 마스킹하지 않음
            return text
        
        elif entity_type in ["KR_RRN", "RRN"]:
            # 주민등록번호: 900514-1234567 -> 900514-*******
            if "-" in text:
                parts = text.split("-")
                if len(parts) == 2:
                    return f"{parts[0]}-{'*' * len(parts[1])}"
            return "*" * len(text)
        
        elif entity_type in ["EMAIL_ADDRESS", "EMAIL"]:
            # 이메일: test@example.com -> t***@e******.com
            if "@" in text:
                local, domain = text.split("@", 1)
                if "." in domain:
                    domain_name, extension = domain.rsplit(".", 1)
                    masked_local = local[0] + "*" * (len(local) - 1) if len(local) > 1 else "*"
                    masked_domain = domain_name[0] + "*" * (len(domain_name) - 1) if len(domain_name) > 1 else "*"
                    return f"{masked_local}@{masked_domain}.{extension}"
                else:
                    masked_local = local[0] + "*" * (len(local) - 1) if len(local) > 1 else "*"
                    masked_domain = domain[0] + "*" * (len(domain) - 1) if len(domain) > 1 else "*"
                    return f"{masked_local}@{masked_domain}"
            return "*" * len(text)
        
        elif entity_type in ["CREDIT_CARD", "KR_CREDIT_CARD"]:
            # 신용카드번호 마스킹 (처음 4자리와 마지막 4자리만 표시)
            clean_card = re.sub(r'[-\s]', '', text)
            if len(clean_card) >= 13:
                visible_start = clean_card[:4]
                visible_end = clean_card[-4:]
                masked_middle = "*" * (len(clean_card) - 8)
                
                if "-" in text:
                    # 하이픈 형태로 마스킹
                    return f"{visible_start}-****-****-{visible_end}"
                elif " " in text:
                    # 공백 형태로 마스킹
                    return f"{visible_start} **** **** {visible_end}"
                else:
                    # 연속 숫자 형태로 마스킹
                    return visible_start + masked_middle + visible_end
            return "*" * len(text)
        
        else:
            # 기본 마스킹: 전체를 ***로
            return "***"
    
    def _create_masked_parts_text(self, original_text: str, entities: List[PIIEntity]) -> str:
        """마스킹된 부분을 포함한 라인들을 추출해서 연결한 텍스트를 생성합니다."""
        if not entities:
            return ""
        
        # 엔티티들을 위치 순으로 정렬
        sorted_entities = sorted(entities, key=lambda x: x.start)
        
        # 마스킹된 부분이 포함된 라인들을 수집
        masked_lines = set()
        
        for entity in sorted_entities:
            # 해당 엔티티가 포함된 라인 찾기
            line_start = original_text.rfind('\n', 0, entity.start) + 1
            line_end = original_text.find('\n', entity.end)
            if line_end == -1:
                line_end = len(original_text)
            
            # 라인 추출
            line = original_text[line_start:line_end]
            
            # 라인에서 마스킹 적용
            masked_line = self._mask_line_with_entities(line, line_start, sorted_entities)
            masked_lines.add(masked_line)
        
        return "\n".join(sorted(masked_lines))
    
    def _mask_line_with_entities(self, line: str, line_start: int, entities: List[PIIEntity]) -> str:
        """라인에서 엔티티들을 마스킹합니다."""
        masked_line = line
        
        # 라인에 포함된 엔티티들 찾기
        line_entities = []
        for entity in entities:
            if line_start <= entity.start < line_start + len(line):
                # 라인 내에서의 상대적 위치 계산
                relative_start = entity.start - line_start
                relative_end = entity.end - line_start
                line_entities.append((relative_start, relative_end, entity))
        
        # 뒤에서부터 마스킹 (인덱스 변화 방지)
        for relative_start, relative_end, entity in reversed(line_entities):
            original_part = line[relative_start:relative_end]
            masked_part = self._mask_entity_text(original_part, entity.entity_type)
            masked_line = masked_line[:relative_start] + masked_part + masked_line[relative_end:]
        
        return masked_line
    
    def analyze_text(self, text: str) -> PIIAnalysisResult:
        """텍스트를 분석하여 개인정보를 탐지하고 마스킹합니다."""
        if not text or not text.strip():
            return PIIAnalysisResult(
                original_text=text,
                masked_text=text,
                entities=[],
                total_entities=0,
                confidence_score=0.0,
                is_sensitive=False,
                masked_parts=[],
                masked_parts_text=""
            )
        
        try:
            entities, masked_parts = self.detect_pii(text)
            masked_text, updated_entities = self.mask_pii(text, entities)
            
            # 실제로 마스킹된 엔티티의 개수로 판단
            total_entities = len(updated_entities)
            confidence_score = max([entity.score for entity in updated_entities]) if updated_entities else 0.0
            is_sensitive = total_entities > 0
            
            # 마스킹된 부분들을 연결해서 하나의 문자열로 만들기
            masked_parts_text = self._create_masked_parts_text(text, updated_entities)
            
            result = PIIAnalysisResult(
                original_text=text,
                masked_text=masked_text,
                entities=updated_entities,
                total_entities=total_entities,
                confidence_score=confidence_score,
                is_sensitive=is_sensitive,
                masked_parts=masked_parts,
                masked_parts_text=masked_parts_text
            )
            
            logger.info(f"텍스트 분석 완료: {total_entities}개 개인정보 발견")
            return result
            
        except Exception as e:
            logger.error(f"텍스트 분석 중 오류 발생: {e}")
            return PIIAnalysisResult(
                original_text=text,
                masked_text=text,
                entities=[],
                total_entities=0,
                confidence_score=0.0,
                is_sensitive=False,
                masked_parts=[],
                masked_parts_text=""
            )


# 싱글톤 인스턴스 생성
_pii_filter_no_name_instance = None

def get_pii_filter_no_name() -> PresidioPIIFilterNoName:
    """PresidioPIIFilterNoName 싱글톤 인스턴스를 반환합니다."""
    global _pii_filter_no_name_instance
    if _pii_filter_no_name_instance is None:
        _pii_filter_no_name_instance = PresidioPIIFilterNoName()
    return _pii_filter_no_name_instance

def mask_sensitive_text(text: str) -> str:
    """텍스트에서 개인정보를 탐지하고 마스킹된 텍스트만 반환합니다."""
    try:
        filter_instance = get_pii_filter_no_name()
        result = filter_instance.analyze_text(text)
        return result.masked_text
    except Exception as e:
        logger.error(f"텍스트 마스킹 중 오류 발생: {e}")
        return text

def analyze_sensitive_text(text: str) -> dict:
    """텍스트에서 개인정보를 탐지하고 상세 결과를 반환합니다."""
    try:
        filter_instance = get_pii_filter_no_name()
        result = filter_instance.analyze_text(text)
        
        # 엔티티 정보를 딕셔너리로 변환
        entities_info = []
        for entity in result.entities:
            entities_info.append({
                "entity_type": entity.entity_type,
                "text": entity.text,
                "masked_text": entity.masked_text,
                "start": entity.start,
                "end": entity.end,
                "score": entity.score
            })
        
        return {
            "masked_text": result.masked_text,
            "masked_parts_text": result.masked_parts_text,
            "is_sensitive": result.is_sensitive,
            "total_entities": result.total_entities,
            "confidence_score": result.confidence_score,
            "entities": entities_info
        }
    except Exception as e:
        logger.error(f"텍스트 분석 중 오류 발생: {e}")
        return {
            "masked_text": text,
            "masked_parts_text": "",
            "is_sensitive": False,
            "total_entities": 0,
            "confidence_score": 0.0,
            "entities": []
        } 