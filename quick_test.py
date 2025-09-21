#!/usr/bin/env python3
"""
빠른 ChromaDB 테스트 스크립트
"""

import os
import sys
import tempfile
import shutil
from datetime import datetime
from dotenv import load_dotenv

# .env 파일 로드
load_dotenv()

# 프로젝트 루트 디렉토리를 Python 경로에 추가
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def quick_test():
    """빠른 테스트 실행"""
    print("🚀 ChromaDB 빠른 테스트 시작")
    
    # 환경 변수 확인
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("❌ OPENAI_API_KEY 환경변수가 설정되지 않았습니다.")
        return False
    
    print("✅ OpenAI API 키 확인 완료")
    
    # 임시 디렉토리 생성
    temp_dir = tempfile.mkdtemp(prefix="quick_test_")
    print(f"📁 임시 디렉토리: {temp_dir}")
    
    try:
        # ChromaDB 매니저 모듈 임포트
        from app.chromadb_manager import create_harmful_content_embedding
        
        # 테스트 키워드
        test_keyword = "테스트 유해 콘텐츠 키워드"
        print(f"📝 테스트 키워드: {test_keyword}")
        
        # 임베딩 생성 테스트
        print("\n🔄 임베딩 생성 중...")
        start_time = datetime.now()
        
        # ChromaDB 매니저를 직접 사용하여 더 세밀한 제어
        from app.chromadb_manager import ChromaDBManager
        
        manager = ChromaDBManager(temp_dir)
        
        # 클라이언트 초기화
        if not manager.initialize_client():
            raise Exception("클라이언트 초기화 실패")
        
        # 임베딩 함수 초기화
        embedding_function = manager.initialize_embedding_function()
        if not embedding_function:
            raise Exception("임베딩 함수 초기화 실패")
        
        # 컬렉션 생성
        if not manager.create_collection(embedding_function):
            raise Exception("컬렉션 생성 실패")
        
        # 문서 추가 (짧은 타임아웃으로 테스트)
        print("문서 추가 시도 중...")
        if not manager.add_document_with_timeout(test_keyword, timeout=10):
            raise Exception("문서 추가 실패")
        
        # 결과 확인
        collection_info = manager.get_collection_info()
        result = {
            "collection_name": collection_info["collection_name"],
            "document_count": collection_info["document_count"],
            "last_added_keyword": test_keyword,
            "upload_dir": temp_dir,
            "chromadb_path": temp_dir,
            "status": "completed"
        }
        
        manager.cleanup()
        
        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()
        
        print(f"⏱️ 처리 시간: {duration:.2f}초")
        print(f"📊 결과: {result}")
        
        # 결과 검증
        if result["status"] == "completed" and result["document_count"] > 0:
            print("✅ 테스트 성공!")
            return True
        else:
            print("❌ 테스트 실패")
            return False
            
    except Exception as e:
        print(f"❌ 테스트 중 오류 발생: {str(e)}")
        return False
        
    finally:
        # 임시 디렉토리 정리
        try:
            shutil.rmtree(temp_dir)
            print(f"🗑️ 임시 디렉토리 정리 완료")
        except Exception as e:
            print(f"⚠️ 임시 디렉토리 정리 실패: {str(e)}")

if __name__ == "__main__":
    success = quick_test()
    sys.exit(0 if success else 1) 