#!/usr/bin/env python3
"""
한국어 이름 탐지의 문제점 분석
"""

import sys
sys.path.append('./app')

from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer
from pii_ner_no_name import get_pii_filter_no_name

def test_korean_names():
    """한국어 이름 탐지 테스트"""
    print("🇰🇷 한국어 이름 탐지의 문제점들")
    print("=" * 60)
    
    # 테스트 케이스들
    test_cases = [
        # 일반적인 이름들
        "홍길동씨가 방문했습니다.",
        "김철수 대리가 연락드렸습니다.", 
        "이영희 과장님께서 승인하셨습니다.",
        
        # 문제가 되는 케이스들
        "사과를 좋아합니다.",  # '사과' - 일반 명사
        "새로운 제품입니다.",  # '새로운' - 형용사
        "주문이 완료되었습니다.",  # '주문' - 일반 명사
        "김치가 맛있어요.",  # '김치' - 음식명
        "문의사항이 있습니다.",  # '문의' - 일반 명사
        
        # 애매한 케이스들
        "김씨가 담당합니다.",  # 성씨만
        "이것은 중요합니다.",  # '이것은' - 지시대명사
        "박스를 포장했습니다.",  # '박스' - 일반 명사
        
        # 외국인 이름
        "John Smith가 방문했습니다.",
        "김철수와 John이 회의했습니다."
    ]
    
    # 1. Presidio 기본 PERSON 탐지
    print("1️⃣ Presidio 기본 PERSON 엔티티 탐지:")
    print("-" * 40)
    
    analyzer = AnalyzerEngine()
    
    for text in test_cases:
        results = analyzer.analyze(text=text, language="en", entities=["PERSON"])
        person_results = [r for r in results if r.entity_type == "PERSON"]
        
        if person_results:
            for result in person_results:
                detected_text = text[result.start:result.end]
                print(f"✅ '{text}' → PERSON: '{detected_text}' (점수: {result.score:.2f})")
        else:
            print(f"❌ '{text}' → 탐지 안됨")
    
    # 2. 간단한 한국어 이름 패턴 테스트
    print(f"\n2️⃣ 간단한 한국어 이름 패턴 테스트:")
    print("-" * 40)
    
    # 한국어 성씨 + 이름 패턴 (매우 단순화)
    korean_surnames = ["김", "이", "박", "최", "정", "강", "조", "윤", "장", "임", "한", "오", "서", "신", "권", "황", "안", "송", "류", "전", "홍", "고", "문", "양", "손", "배", "조", "백", "허", "유", "남", "심", "노", "정", "하", "곽", "성", "차", "주", "우", "구", "신", "임", "나", "전", "민", "유", "진", "지", "엄", "채", "원", "천", "방", "공", "강", "현", "함", "변", "염", "양", "변", "여", "추", "노", "도", "소", "신", "석", "선", "설", "마", "길", "연", "위", "표", "명", "기", "반", "왕", "금", "옥", "육", "인", "맹", "제", "모", "장", "남", "탁", "국", "여", "진", "어", "은", "편", "구", "용"]
    
    import re
    
    # 매우 단순한 패턴: 성씨 + 한글 1-2자
    simple_name_pattern = f"({'|'.join(korean_surnames)})[가-힣]{{1,2}}"
    
    print(f"사용 패턴: {simple_name_pattern}")
    print()
    
    for text in test_cases:
        matches = re.findall(simple_name_pattern, text)
        if matches:
            print(f"✅ '{text}' → 매칭: {matches}")
        else:
            print(f"❌ '{text}' → 매칭 안됨")

def analyze_problems():
    """한국어 이름 탐지의 문제점 분석"""
    print(f"\n🔍 한국어 이름 탐지의 주요 문제점들")
    print("=" * 60)
    
    problems = [
        {
            "문제": "1. 동형이의어 (동일한 형태, 다른 의미)",
            "예시": [
                "'사과' → 이름 vs 과일",
                "'김치' → 성씨+이름 vs 음식",
                "'새로운' → 이름 vs 형용사"
            ]
        },
        {
            "문제": "2. 문맥 의존성",
            "예시": [
                "'김씨' → 성씨만으론 개인 식별 어려움",
                "'이것은' → '이'가 성씨인지 지시대명사인지 모호",
                "'박스' → '박'이 성씨인지 명사인지 모호"
            ]
        },
        {
            "문제": "3. 조사/어미 결합",
            "예시": [
                "'홍길동이' → '길동이'만 탐지 가능성",
                "'김철수께서' → 조사 분리 필요",
                "'이영희가' → 경계 설정 어려움"
            ]
        },
        {
            "문제": "4. 불완전한 성씨 목록",
            "예시": [
                "희귀 성씨 누락 가능성",
                "새로운 귀화 성씨",
                "한자 성씨의 다양한 읽기"
            ]
        },
        {
            "문제": "5. 개인정보보호 vs 정확성 딜레마",
            "예시": [
                "과탐지 → 일반 단어까지 마스킹",
                "과소탐지 → 실제 이름 놓침",
                "정밀도 vs 재현율 트레이드오프"
            ]
        }
    ]
    
    for i, problem in enumerate(problems, 1):
        print(f"{problem['문제']}")
        for example in problem['예시']:
            print(f"   • {example}")
        print()

def solutions_and_alternatives():
    """해결 방안과 대안들"""
    print(f"💡 해결 방안과 대안들")
    print("=" * 60)
    
    solutions = [
        {
            "방법": "1. NLP 기반 접근",
            "설명": "형태소 분석 + 개체명 인식",
            "장점": "문맥 고려, 높은 정확도",
            "단점": "무거운 모델, 느린 속도, 높은 리소스"
        },
        {
            "방법": "2. 화이트리스트 접근",
            "설명": "알려진 이름 목록 기반 매칭",
            "장점": "높은 정밀도",
            "단점": "새로운 이름 놓침, 목록 관리 부담"
        },
        {
            "방법": "3. 하이브리드 접근",
            "설명": "패턴 + NLP + 문맥 분석 조합",
            "장점": "균형잡힌 성능",
            "단점": "복잡한 구현"
        },
        {
            "방법": "4. 사용자 정의 모드",
            "설명": "도메인별 커스터마이징",
            "장점": "특정 상황에 최적화",
            "단점": "범용성 부족"
        },
        {
            "방법": "5. 이름 탐지 제외 (현재 프로젝트)",
            "설명": "다른 PII에 집중, 이름은 수동 처리",
            "장점": "안정적, 오탐지 최소화",
            "단점": "이름 개인정보 누락"
        }
    ]
    
    for solution in solutions:
        print(f"🎯 {solution['방법']}")
        print(f"   설명: {solution['설명']}")
        print(f"   장점: {solution['장점']}")
        print(f"   단점: {solution['단점']}")
        print()

if __name__ == "__main__":
    test_korean_names()
    analyze_problems()
    solutions_and_alternatives() 