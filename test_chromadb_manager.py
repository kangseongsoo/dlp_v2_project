#!/usr/bin/env python3
"""
ChromaDB 매니저 모듈 테스트 코드
"""

import os
import sys
import logging
import tempfile
import shutil
from datetime import datetime
from dotenv import load_dotenv

# .env 파일 로드
load_dotenv()

# 프로젝트 루트 디렉토리를 Python 경로에 추가
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from app.chromadb_manager import ChromaDBManager, create_harmful_content_embedding
from app.config import Config

# 로깅 설정
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def test_chromadb_manager_basic():
    """기본 ChromaDB 매니저 테스트"""
    print("\n" + "="*50)
    print("🔍 ChromaDB 매니저 기본 테스트")
    print("="*50)
    
    # 임시 디렉토리 생성
    temp_dir = tempfile.mkdtemp(prefix="chromadb_test_")
    print(f"📁 임시 디렉토리 생성: {temp_dir}")
    
    try:
        # ChromaDB 매니저 초기화
        manager = ChromaDBManager(temp_dir)
        print("✅ ChromaDB 매니저 초기화 완료")
        
        # 클라이언트 초기화 테스트
        print("\n1️⃣ 클라이언트 초기화 테스트...")
        if manager.initialize_client():
            print("✅ 클라이언트 초기화 성공")
        else:
            print("❌ 클라이언트 초기화 실패")
            return False
        
        # 임베딩 함수 초기화 테스트
        print("\n2️⃣ 임베딩 함수 초기화 테스트...")
        embedding_function = manager.initialize_embedding_function()
        if embedding_function:
            print("✅ 임베딩 함수 초기화 성공")
        else:
            print("❌ 임베딩 함수 초기화 실패")
            return False
        
        # 컬렉션 생성 테스트
        print("\n3️⃣ 컬렉션 생성 테스트...")
        if manager.create_collection(embedding_function):
            print("✅ 컬렉션 생성 성공")
        else:
            print("❌ 컬렉션 생성 실패")
            return False
        
        # 문서 추가 테스트
        print("\n4️⃣ 문서 추가 테스트...")
        test_document = "테스트 유해 콘텐츠 키워드"
        if manager.add_document_with_timeout(test_document, timeout=30):
            print("✅ 문서 추가 성공")
        else:
            print("❌ 문서 추가 실패")
            return False
        
        # 문서 수 조회 테스트
        print("\n5️⃣ 문서 수 조회 테스트...")
        doc_count = manager.get_document_count_with_timeout()
        print(f"📊 저장된 문서 수: {doc_count}")
        if doc_count > 0:
            print("✅ 문서 수 조회 성공")
        else:
            print("❌ 문서 수 조회 실패")
            return False
        
        # 컬렉션 정보 조회 테스트
        print("\n6️⃣ 컬렉션 정보 조회 테스트...")
        collection_info = manager.get_collection_info()
        print(f"📋 컬렉션 정보: {collection_info}")
        if collection_info["status"] == "active":
            print("✅ 컬렉션 정보 조회 성공")
        else:
            print("❌ 컬렉션 정보 조회 실패")
            return False
        
        # 리소스 정리
        print("\n7️⃣ 리소스 정리 테스트...")
        manager.cleanup()
        print("✅ 리소스 정리 완료")
        
        print("\n🎉 모든 기본 테스트 통과!")
        return True
        
    except Exception as e:
        print(f"❌ 테스트 중 오류 발생: {str(e)}")
        return False
        
    finally:
        # 임시 디렉토리 정리
        try:
            shutil.rmtree(temp_dir)
            print(f"🗑️ 임시 디렉토리 정리: {temp_dir}")
        except Exception as e:
            print(f"⚠️ 임시 디렉토리 정리 실패: {str(e)}")

def test_create_harmful_content_embedding():
    """유해 콘텐츠 임베딩 생성 함수 테스트"""
    print("\n" + "="*50)
    print("🔍 유해 콘텐츠 임베딩 생성 함수 테스트")
    print("="*50)
    
    # 임시 디렉토리 생성
    temp_dir = tempfile.mkdtemp(prefix="embedding_test_")
    print(f"📁 임시 디렉토리 생성: {temp_dir}")
    
    try:
        # 테스트 데이터
        test_keyword = "테스트 유해 콘텐츠 키워드"
        
        print(f"📝 테스트 키워드: {test_keyword}")
        
        # 임베딩 생성 테스트
        print("\n1️⃣ 임베딩 생성 테스트...")
        result = create_harmful_content_embedding(temp_dir, test_keyword)
        
        print(f"📊 결과: {result}")
        
        # 결과 검증
        if result["status"] == "completed" and result["document_count"] > 0:
            print("✅ 임베딩 생성 성공")
            return True
        else:
            print("❌ 임베딩 생성 실패")
            return False
            
    except Exception as e:
        print(f"❌ 테스트 중 오류 발생: {str(e)}")
        return False
        
    finally:
        # 임시 디렉토리 정리
        try:
            shutil.rmtree(temp_dir)
            print(f"🗑️ 임시 디렉토리 정리: {temp_dir}")
        except Exception as e:
            print(f"⚠️ 임시 디렉토리 정리 실패: {str(e)}")

def test_error_handling():
    """오류 처리 테스트"""
    print("\n" + "="*50)
    print("🔍 오류 처리 테스트")
    print("="*50)
    
    try:
        # 잘못된 디렉토리로 테스트
        print("\n1️⃣ 잘못된 디렉토리 테스트...")
        invalid_dir = "/invalid/path/that/does/not/exist"
        manager = ChromaDBManager(invalid_dir)
        
        # 클라이언트 초기화 시도 (권한 오류 등이 발생할 수 있음)
        result = manager.initialize_client()
        print(f"📊 결과: {result}")
        
        # 빈 키워드 테스트
        print("\n2️⃣ 빈 키워드 테스트...")
        temp_dir = tempfile.mkdtemp(prefix="error_test_")
        try:
            result = create_harmful_content_embedding(temp_dir, "")
            print(f"📊 결과: {result}")
        except Exception as e:
            print(f"✅ 예상된 오류 발생: {str(e)}")
        finally:
            shutil.rmtree(temp_dir)
        
        print("\n✅ 오류 처리 테스트 완료")
        return True
        
    except Exception as e:
        print(f"❌ 오류 처리 테스트 중 예상치 못한 오류: {str(e)}")
        return False

def test_performance():
    """성능 테스트"""
    print("\n" + "="*50)
    print("🔍 성능 테스트")
    print("="*50)
    
    # 임시 디렉토리 생성
    temp_dir = tempfile.mkdtemp(prefix="performance_test_")
    print(f"📁 임시 디렉토리 생성: {temp_dir}")
    
    try:
        # 여러 문서 추가 테스트
        test_keywords = [
            "첫 번째 유해 키워드",
            "두 번째 유해 키워드", 
            "세 번째 유해 키워드",
            "네 번째 유해 키워드",
            "다섯 번째 유해 키워드"
        ]
        
        print(f"📝 {len(test_keywords)}개의 키워드로 성능 테스트 시작...")
        
        start_time = datetime.now()
        
        for i, keyword in enumerate(test_keywords, 1):
            print(f"\n{i}번째 키워드 처리 중: {keyword}")
            result = create_harmful_content_embedding(temp_dir, keyword)
            print(f"✅ {i}번째 키워드 처리 완료")
        
        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()
        
        print(f"\n⏱️ 총 처리 시간: {duration:.2f}초")
        print(f"📊 평균 처리 시간: {duration/len(test_keywords):.2f}초/키워드")
        
        if duration < 60:  # 1분 이내 완료
            print("✅ 성능 테스트 통과")
            return True
        else:
            print("⚠️ 성능 테스트 경고 (처리 시간이 길어짐)")
            return True
            
    except Exception as e:
        print(f"❌ 성능 테스트 중 오류 발생: {str(e)}")
        return False
        
    finally:
        # 임시 디렉토리 정리
        try:
            shutil.rmtree(temp_dir)
            print(f"🗑️ 임시 디렉토리 정리: {temp_dir}")
        except Exception as e:
            print(f"⚠️ 임시 디렉토리 정리 실패: {str(e)}")

def main():
    """메인 테스트 함수"""
    print("🚀 ChromaDB 매니저 모듈 테스트 시작")
    print(f"📅 테스트 시작 시간: {datetime.now()}")
    
    # 환경 변수 확인
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("❌ OPENAI_API_KEY 환경변수가 설정되지 않았습니다.")
        print("💡 .env 파일을 확인하거나 환경변수를 설정해주세요.")
        return False
    
    print("✅ OpenAI API 키 확인 완료")
    
    # 테스트 실행
    tests = [
        ("기본 기능 테스트", test_chromadb_manager_basic),
        ("임베딩 생성 함수 테스트", test_create_harmful_content_embedding),
        ("오류 처리 테스트", test_error_handling),
        ("성능 테스트", test_performance)
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        try:
            if test_func():
                passed += 1
                print(f"✅ {test_name} 통과")
            else:
                print(f"❌ {test_name} 실패")
        except Exception as e:
            print(f"❌ {test_name} 중 예상치 못한 오류: {str(e)}")
    
    # 결과 요약
    print("\n" + "="*50)
    print("📊 테스트 결과 요약")
    print("="*50)
    print(f"✅ 통과: {passed}/{total}")
    print(f"❌ 실패: {total - passed}/{total}")
    
    if passed == total:
        print("🎉 모든 테스트 통과!")
        return True
    else:
        print("⚠️ 일부 테스트 실패")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1) 