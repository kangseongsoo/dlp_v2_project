#!/usr/bin/env python3
"""
Presidio 기본 사용법 튜토리얼
"""

from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer
from presidio_anonymizer import AnonymizerEngine

def basic_presidio_usage():
    """Presidio 기본 사용법"""
    print("🔍 1. 기본 Presidio 사용법")
    print("=" * 50)
    
    # 1. 분석기와 익명화 엔진 초기화
    analyzer = AnalyzerEngine()
    anonymizer = AnonymizerEngine()
    
    # 2. 텍스트 분석
    text = "My name is John Smith and my email is john.smith@example.com. My phone number is 555-123-4567."
    
    # PII 탐지
    results = analyzer.analyze(text=text, language="en")
    
    print(f"원본 텍스트: {text}")
    print(f"탐지된 PII: {len(results)}개")
    
    for result in results:
        detected_text = text[result.start:result.end]
        print(f"  - {result.entity_type}: '{detected_text}' (점수: {result.score:.2f})")
    
    # 3. 익명화 (마스킹)
    anonymized_result = anonymizer.anonymize(text=text, analyzer_results=results)
    print(f"익명화된 텍스트: {anonymized_result.text}")

def custom_pattern_example():
    """커스텀 패턴 추가 예제"""
    print("\n🛠️ 2. 커스텀 패턴 추가")
    print("=" * 50)
    
    # 분석기 초기화
    analyzer = AnalyzerEngine()
    
    # 한국 전화번호 패턴 정의
    korean_phone_pattern = Pattern(
        name="korean_phone_pattern",
        regex=r"01[0-9][-]?\d{3,4}[-]?\d{4}",
        score=0.8
    )
    
    # 패턴 인식기 생성
    korean_phone_recognizer = PatternRecognizer(
        supported_language="en",
        supported_entity="KOREAN_PHONE",
        patterns=[korean_phone_pattern]
    )
    
    # 분석기에 추가
    analyzer.registry.add_recognizer(korean_phone_recognizer)
    
    # 테스트
    text = "제 연락처는 010-1234-5678입니다. Contact me at john@example.com"
    results = analyzer.analyze(text=text, language="en")
    
    print(f"원본 텍스트: {text}")
    print(f"탐지된 PII: {len(results)}개")
    
    for result in results:
        detected_text = text[result.start:result.end]
        print(f"  - {result.entity_type}: '{detected_text}' (점수: {result.score:.2f})")

def anonymization_options():
    """다양한 익명화 옵션"""
    print("\n🎭 3. 다양한 익명화 옵션")
    print("=" * 50)
    
    analyzer = AnalyzerEngine()
    anonymizer = AnonymizerEngine()
    
    text = "John Smith's email is john.smith@example.com and his phone is 555-123-4567"
    results = analyzer.analyze(text=text, language="en")
    
    print(f"원본: {text}")
    
    # 기본 마스킹
    masked = anonymizer.anonymize(text=text, analyzer_results=results)
    print(f"기본 마스킹: {masked.text}")
    
    # 커스텀 마스킹
    from presidio_anonymizer.entities import OperatorConfig
    
    operators = {
        "PERSON": OperatorConfig("replace", {"new_value": "[PERSON]"}),
        "EMAIL_ADDRESS": OperatorConfig("mask", {
            "chars_to_mask": 5, 
            "masking_char": "*",
            "from_end": False
        }),
        "PHONE_NUMBER": OperatorConfig("redact", {})
    }
    
    custom_masked = anonymizer.anonymize(
        text=text, 
        analyzer_results=results,
        operators=operators
    )
    print(f"커스텀 마스킹: {custom_masked.text}")

def advanced_configuration():
    """고급 설정"""
    print("\n⚙️ 4. 고급 설정")
    print("=" * 50)
    
    # 특정 엔티티만 탐지
    analyzer = AnalyzerEngine()
    
    text = "John Smith's email is john@example.com, phone: 555-123-4567, SSN: 123-45-6789"
    
    # 이메일과 전화번호만 탐지
    specific_results = analyzer.analyze(
        text=text,
        language="en",
        entities=["EMAIL_ADDRESS", "PHONE_NUMBER"]  # 특정 엔티티만
    )
    
    print("특정 엔티티만 탐지 (EMAIL, PHONE):")
    for result in specific_results:
        detected_text = text[result.start:result.end]
        print(f"  - {result.entity_type}: '{detected_text}'")
    
    # 임계값 설정
    high_confidence_results = analyzer.analyze(
        text=text,
        language="en",
        score_threshold=0.8  # 높은 신뢰도만
    )
    
    print(f"\n높은 신뢰도(0.8+)만: {len(high_confidence_results)}개")
    for result in high_confidence_results:
        detected_text = text[result.start:result.end]
        print(f"  - {result.entity_type}: '{detected_text}' (점수: {result.score:.2f})")

def korean_example():
    """한국어 예제 (현재 프로젝트 방식)"""
    print("\n🇰🇷 5. 한국어 PII 탐지 (현재 프로젝트)")
    print("=" * 50)
    
    import sys
    sys.path.append('/home/dlp/app')
    from pii_ner_no_name import get_pii_filter_no_name
    
    # 현재 프로젝트의 PII 필터 사용
    pii_filter = get_pii_filter_no_name()
    
    text = "홍길동의 연락처는 010-1234-5678이고, 이메일은 hong@example.com, 주민번호는 900101-1234567입니다."
    
    result = pii_filter.analyze_text(text)
    
    print(f"원본: {text}")
    print(f"마스킹: {result.masked_text}")
    print(f"탐지된 개인정보: {result.total_entities}개")
    
    for entity in result.entities:
        print(f"  - {entity.entity_type}: '{entity.text}' → '{entity.masked_text}' (점수: {entity.score:.2f})")

if __name__ == "__main__":
    basic_presidio_usage()
    custom_pattern_example()
    anonymization_options()
    advanced_configuration()
    korean_example() 