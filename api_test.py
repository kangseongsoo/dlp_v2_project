import requests
import json
import sys
from typing import Dict, Any

# API 서버 설정
BASE_URL = "http://localhost:8000"

def print_banner():
    """프로그램 시작 배너 출력"""
    print("\n" + "="*60)
    print("        DLP API 테스트 프로그램")
    print("="*60)

def show_menu():
    """메뉴 출력"""
    print("\n📋 사용 가능한 API:")
    print("1. 텍스트 정규화 (/normalize)")
    print("2. 유해성 탐지 (/normalize_detect)")
    print("3. 개인정보 탐지 및 마스킹 (/detect_pii)")
    print("4. API 상태 확인 (/)")
    print("5. 헬스 체크 (/health)")
    print("6. 종료")
    print("-" * 40)

def get_user_input() -> str:
    """사용자로부터 텍스트 입력 받기"""
    print("\n📝 테스트할 텍스트를 입력하세요:")
    text = input("> ")
    return text

def call_api(endpoint: str, method: str = "GET", data: Dict = None) -> Dict[str, Any]:
    """API 호출"""
    url = f"{BASE_URL}{endpoint}"
    
    try:
        if method == "GET":
            response = requests.get(url)
        elif method == "POST":
            headers = {"Content-Type": "application/json"}
            response = requests.post(url, json=data, headers=headers)
        
        response.raise_for_status()
        return {
            "success": True,
            "status_code": response.status_code,
            "data": response.json()
        }
    
    except requests.exceptions.ConnectionError:
        return {
            "success": False,
            "error": "API 서버에 연결할 수 없습니다. 서버가 실행 중인지 확인하세요."
        }
    except requests.exceptions.HTTPError as e:
        return {
            "success": False,
            "error": f"HTTP 오류: {e.response.status_code}",
            "details": e.response.text
        }
    except Exception as e:
        return {
            "success": False,
            "error": f"예상치 못한 오류: {str(e)}"
        }

def print_result(result: Dict[str, Any]):
    """결과 출력"""
    print("\n" + "="*50)
    print("📊 결과:")
    print("="*50)
    
    if result["success"]:
        print(f"✅ 상태 코드: {result['status_code']}")
        print("\n📄 응답 데이터:")
        print(json.dumps(result["data"], ensure_ascii=False, indent=2))
    else:
        print("❌ 오류 발생:")
        print(f"   {result['error']}")
        if "details" in result:
            print(f"   세부 정보: {result['details']}")
    
    print("="*50)

def test_normalize_api():
    """텍스트 정규화 API 테스트"""
    text = get_user_input()
    if not text.strip():
        print("❌ 텍스트를 입력해주세요.")
        return
    
    print(f"\n🔄 텍스트 정규화 중... ('{text[:30]}...')")
    result = call_api("/normalize", "POST", {"text": text})
    print_result(result)

def test_toxicity_api():
    """유해성 탐지 API 테스트"""
    text = get_user_input()
    if not text.strip():
        print("❌ 텍스트를 입력해주세요.")
        return
    
    print(f"\n🔍 유해성 탐지 중... ('{text[:30]}...')")
    result = call_api("/normalize_detect", "POST", {"text": text})
    print_result(result)

def test_pii_api():
    """개인정보 탐지 API 테스트"""
    text = get_user_input()
    if not text.strip():
        print("❌ 텍스트를 입력해주세요.")
        return
    
    print(f"\n🔒 개인정보 탐지 및 마스킹 중... ('{text[:30]}...')")
    result = call_api("/detect_pii", "POST", {"text": text})
    print_result(result)

def test_status_api():
    """API 상태 확인"""
    print("\n⚡ API 상태 확인 중...")
    result = call_api("/")
    print_result(result)

def test_health_api():
    """헬스 체크"""
    print("\n💚 헬스 체크 중...")
    result = call_api("/health")
    print_result(result)

def main():
    """메인 프로그램"""
    print_banner()
    
    while True:
        show_menu()
        
        try:
            choice = input("\n선택하세요 (1-6): ").strip()
            
            if choice == "1":
                test_normalize_api()
            elif choice == "2":
                test_toxicity_api()
            elif choice == "3":
                test_pii_api()
            elif choice == "4":
                test_status_api()
            elif choice == "5":
                test_health_api()
            elif choice == "6":
                print("\n👋 프로그램을 종료합니다.")
                sys.exit(0)
            else:
                print("❌ 잘못된 선택입니다. 1-6 사이의 숫자를 입력해주세요.")
                
        except KeyboardInterrupt:
            print("\n\n👋 프로그램을 종료합니다.")
            sys.exit(0)
        except Exception as e:
            print(f"\n❌ 오류 발생: {str(e)}")

if __name__ == "__main__":
    main()
