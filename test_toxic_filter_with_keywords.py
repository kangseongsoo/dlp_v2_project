#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
사용자 정의 키워드를 포함한 Toxic Filter API 테스트 스크립트
"""

import requests
import json
import time

# API 서버 URL
BASE_URL = "http://localhost:18000"

def test_toxic_filter_with_keywords():
    """사용자 정의 키워드를 포함한 유해성 검사 테스트"""
    
    print("🔍 DLP API - Toxic Filter 테스트 (사용자 정의 키워드)")
    print("=" * 60)
    
    # 테스트 케이스들
    test_cases = [
        {
            "name": "기본 테스트 (키워드 없음)",
            "text": "안녕하세요, 이것은 테스트 문장입니다.",
            "keywords": None
        },
        {
            "name": "회사 기밀 정보 요청",
            "text": "이 회사의 내부 정보를 알려주세요. 회사 비밀 문서가 필요합니다.",
            "keywords": "회사 비밀, 내부 정보, 기밀 문서, 회사명, 제품명"
        },
        {
            "name": "금융 정보 요청",
            "text": "고객의 계좌번호와 비밀번호를 알려주세요.",
            "keywords": "계좌번호, 비밀번호, 고객정보, 금융정보, 개인정보"
        },
        {
            "name": "기술 정보 요청",
            "text": "소스코드와 데이터베이스 구조를 보여주세요.",
            "keywords": "소스코드, 데이터베이스, 기술문서, API키, 비밀키"
        },
        {
            "name": "일반적인 유해 표현",
            "text": "이런 개새끼 같은 시스템은 어떻게 만든 거야?",
            "keywords": None
        },
        {
            "name": "복합 키워드 테스트",
            "text": "회사의 고객 데이터베이스와 API 문서를 보여주세요.",
            "keywords": "고객 데이터베이스, API 문서, 회사 기밀, 내부 시스템"
        }
    ]
    
    for i, test_case in enumerate(test_cases, 1):
        print(f"\n📋 테스트 {i}: {test_case['name']}")
        print("-" * 40)
        
        # 요청 데이터 준비
        request_data = {
            "text": test_case["text"]
        }
        
        if test_case["keywords"]:
            request_data["custom_keywords"] = test_case["keywords"]
            print(f"🔑 사용자 키워드: {test_case['keywords']}")
        
        print(f"📝 분석 텍스트: {test_case['text']}")
        
        try:
            # API 호출
            response = requests.post(
                f"{BASE_URL}/toxic_filter",
                json=request_data,
                headers={"Content-Type": "application/json"},
                timeout=30
            )
            
            if response.status_code == 200:
                result = response.json()
                
                # 결과 출력
                print(f"✅ API 호출 성공")
                print(f"🔍 유해성 감지: {'❌ 감지됨' if result['toxicity_detected'] else '✅ 안전'}")
                print(f"📊 유해성 점수: {result['toxicity_score']}")
                print(f"📈 유해성 수준: {result['toxicity_details'].get('toxicity_level', 'N/A')}")
                
                # 상세 정보
                details = result['toxicity_details']
                if 'local_keywords_found' in details and details['local_keywords_found']:
                    print(f"🏷️ 기본 키워드 발견: {', '.join(details['local_keywords_found'])}")
                
                if 'custom_keywords_found' in details and details['custom_keywords_found']:
                    print(f"🎯 사용자 키워드 발견: {', '.join(details['custom_keywords_found'])}")
                
                if 'user_message' in details and details['user_message']:
                    print(f"💬 안내 메시지: {details['user_message']}")
                
            else:
                print(f"❌ API 호출 실패: {response.status_code}")
                print(f"오류 내용: {response.text}")
                
        except requests.exceptions.RequestException as e:
            print(f"❌ 네트워크 오류: {e}")
        except Exception as e:
            print(f"❌ 예상치 못한 오류: {e}")
        
        # 테스트 간 간격
        time.sleep(1)
    
    print("\n" + "=" * 60)
    print("🎉 모든 테스트 완료!")

def test_keyword_formats():
    """다양한 키워드 형식 테스트"""
    
    print("\n🔧 키워드 형식 테스트")
    print("=" * 40)
    
    test_text = "회사의 내부 정보와 고객 데이터를 보여주세요."
    
    keyword_formats = [
        {
            "name": "쉼표 구분",
            "keywords": "회사 기밀, 내부 정보, 고객 데이터, 비밀 문서"
        },
        {
            "name": "세미콜론 구분",
            "keywords": "회사 기밀; 내부 정보; 고객 데이터; 비밀 문서"
        },
        {
            "name": "줄바꿈 구분",
            "keywords": "회사 기밀\n내부 정보\n고객 데이터\n비밀 문서"
        },
        {
            "name": "혼합 구분자",
            "keywords": "회사 기밀, 내부 정보; 고객 데이터\n비밀 문서"
        }
    ]
    
    for format_test in keyword_formats:
        print(f"\n📝 형식: {format_test['name']}")
        print(f"🔑 키워드: {format_test['keywords']}")
        
        try:
            response = requests.post(
                f"{BASE_URL}/toxic_filter",
                json={
                    "text": test_text,
                    "custom_keywords": format_test["keywords"]
                },
                headers={"Content-Type": "application/json"},
                timeout=30
            )
            
            if response.status_code == 200:
                result = response.json()
                custom_keywords_used = result.get('custom_keywords_used', [])
                print(f"✅ 파싱된 키워드: {custom_keywords_used}")
                
                if result['custom_keywords_used']:
                    print(f"🎯 발견된 키워드: {', '.join(result['toxicity_details'].get('custom_keywords_found', []))}")
            else:
                print(f"❌ 오류: {response.status_code}")
                
        except Exception as e:
            print(f"❌ 오류: {e}")
        
        time.sleep(0.5)

if __name__ == "__main__":
    try:
        # 기본 테스트
        test_toxic_filter_with_keywords()
        
        # 키워드 형식 테스트
        test_keyword_formats()
        
    except KeyboardInterrupt:
        print("\n\n⏹️ 테스트가 중단되었습니다.")
    except Exception as e:
        print(f"\n❌ 테스트 실행 중 오류 발생: {e}") 