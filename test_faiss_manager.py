#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
FAISS 매니저 모듈 테스트
"""

import os
import sys
import tempfile
import shutil
from datetime import datetime
from dotenv import load_dotenv

# .env 파일 로드
load_dotenv()

# app 모듈 경로 추가
sys.path.append(os.path.join(os.path.dirname(__file__), 'app'))

def test_faiss_manager():
    """FAISS 매니저 기본 테스트"""
    print("🚀 FAISS 매니저 모듈 테스트 시작")
    print(f"📅 테스트 시작 시간: {datetime.now()}")
    
    # OpenAI API 키 확인
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("❌ OPENAI_API_KEY 환경변수가 설정되지 않았습니다.")
        print("💡 .env 파일을 확인하거나 환경변수를 설정해주세요.")
        return False
    
    print("✅ OpenAI API 키 확인 완료")
    
    # 임시 디렉토리 생성
    temp_dir = tempfile.mkdtemp(prefix="faiss_test_")
    print(f"📁 임시 디렉토리 생성: {temp_dir}")
    
    try:
        from faiss_manager import FAISSManager
        
        print("=" * 50)
        print("🔍 FAISS 매니저 기본 테스트")
        print("=" * 50)
        
        # 1. FAISS 매니저 초기화
        print("1️⃣ FAISS 매니저 초기화 테스트...")
        faiss_manager = FAISSManager(temp_dir)
        print("✅ FAISS 매니저 초기화 완료")
        
        # 2. 인덱스 초기화
        print("2️⃣ 인덱스 초기화 테스트...")
        if not faiss_manager.initialize_index():
            raise Exception("인덱스 초기화 실패")
        print("✅ 인덱스 초기화 성공")
        
        # 3. 문서 추가 테스트
        print("3️⃣ 문서 추가 테스트...")
        test_keyword = "테스트 유해 콘텐츠 키워드"
        if not faiss_manager.add_document(test_keyword):
            raise Exception("문서 추가 실패")
        print("✅ 문서 추가 성공")
        
        # 4. 문서 수 조회 테스트
        print("4️⃣ 문서 수 조회 테스트...")
        doc_count = faiss_manager.get_document_count()
        print(f"📊 저장된 문서 수: {doc_count}")
        if doc_count != 1:
            raise Exception(f"문서 수 불일치: 예상 1, 실제 {doc_count}")
        print("✅ 문서 수 조회 성공")
        
        # 5. 인덱스 정보 조회 테스트
        print("5️⃣ 인덱스 정보 조회 테스트...")
        index_info = faiss_manager.get_index_info()
        print(f"📋 인덱스 정보: {index_info}")
        print("✅ 인덱스 정보 조회 성공")
        
        # 6. 유사도 검색 테스트
        print("6️⃣ 유사도 검색 테스트...")
        search_results = faiss_manager.search_similar("테스트 유해 콘텐츠", n_results=5)
        print(f"🔍 검색 결과: {len(search_results)}개")
        for i, result in enumerate(search_results):
            print(f"  {i+1}. 키워드: {result['keyword']}, 유사도: {result['similarity_score']:.3f}")
        print("✅ 유사도 검색 성공")
        
        # 7. 리소스 정리
        print("7️⃣ 리소스 정리...")
        faiss_manager.cleanup()
        print("✅ 리소스 정리 완료")
        
        print("=" * 50)
        print("🎉 모든 테스트 통과!")
        print("=" * 50)
        
        return True
        
    except Exception as e:
        print(f"❌ 테스트 실패: {str(e)}")
        import traceback
        traceback.print_exc()
        return False
        
    finally:
        # 임시 디렉토리 정리
        try:
            shutil.rmtree(temp_dir)
            print(f"🗑️ 임시 디렉토리 정리: {temp_dir}")
        except Exception as e:
            print(f"⚠️ 임시 디렉토리 정리 실패: {str(e)}")

def test_create_harmful_content_embedding():
    """create_harmful_content_embedding 함수 테스트"""
    print("\n" + "=" * 50)
    print("🔍 create_harmful_content_embedding 함수 테스트")
    print("=" * 50)
    
    # 임시 디렉토리 생성
    temp_dir = tempfile.mkdtemp(prefix="faiss_embedding_test_")
    print(f"📁 임시 디렉토리: {temp_dir}")
    
    try:
        from faiss_manager import create_harmful_content_embedding
        
        test_keyword = "테스트 유해 콘텐츠 키워드"
        print(f"📝 테스트 키워드: {test_keyword}")
        
        # 임베딩 생성
        result = create_harmful_content_embedding(temp_dir, test_keyword)
        
        print(f"📊 결과: {result}")
        
        # 결과 검증
        if result["status"] != "completed":
            raise Exception(f"상태가 completed가 아님: {result['status']}")
        
        if result["document_count"] != 1:
            raise Exception(f"문서 수가 1이 아님: {result['document_count']}")
        
        if result["last_added_keyword"] != test_keyword:
            raise Exception(f"키워드가 일치하지 않음: {result['last_added_keyword']}")
        
        print("✅ create_harmful_content_embedding 테스트 성공")
        return True
        
    except Exception as e:
        print(f"❌ create_harmful_content_embedding 테스트 실패: {str(e)}")
        import traceback
        traceback.print_exc()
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
    print("\n" + "=" * 50)
    print("🔍 오류 처리 테스트")
    print("=" * 50)
    
    try:
        from faiss_manager import FAISSManager
        
        # 1. 잘못된 디렉토리 테스트
        print("1️⃣ 잘못된 디렉토리 테스트...")
        try:
            faiss_manager = FAISSManager("/invalid/path/that/does/not/exist")
            faiss_manager.initialize_index()
            print("✅ 잘못된 디렉토리에서도 정상 동작 (자동 생성)")
        except Exception as e:
            print(f"❌ 잘못된 디렉토리 테스트 실패: {str(e)}")
        
        # 2. 빈 키워드 테스트
        print("2️⃣ 빈 키워드 테스트...")
        temp_dir = tempfile.mkdtemp(prefix="faiss_error_test_")
        try:
            faiss_manager = FAISSManager(temp_dir)
            faiss_manager.initialize_index()
            
            # 빈 키워드 추가 시도
            result = faiss_manager.add_document("")
            if not result:
                print("✅ 빈 키워드 적절히 처리됨")
            else:
                print("⚠️ 빈 키워드가 추가됨 (예상과 다름)")
                
        except Exception as e:
            print(f"❌ 빈 키워드 테스트 실패: {str(e)}")
        finally:
            shutil.rmtree(temp_dir)
        
        print("✅ 오류 처리 테스트 완료")
        return True
        
    except Exception as e:
        print(f"❌ 오류 처리 테스트 실패: {str(e)}")
        return False

def test_performance():
    """성능 테스트"""
    print("\n" + "=" * 50)
    print("🔍 성능 테스트")
    print("=" * 50)
    
    # 임시 디렉토리 생성
    temp_dir = tempfile.mkdtemp(prefix="faiss_performance_test_")
    print(f"📁 임시 디렉토리: {temp_dir}")
    
    try:
        from faiss_manager import FAISSManager
        import time
        
        faiss_manager = FAISSManager(temp_dir)
        faiss_manager.initialize_index()
        
        # 여러 키워드 추가
        test_keywords = [
            "첫 번째 유해 키워드",
            "두 번째 유해 키워드", 
            "세 번째 유해 키워드",
            "네 번째 유해 키워드",
            "다섯 번째 유해 키워드"
        ]
        
        print(f"📝 {len(test_keywords)}개 키워드 추가 중...")
        start_time = time.time()
        
        for i, keyword in enumerate(test_keywords):
            print(f"  {i+1}/{len(test_keywords)}: {keyword}")
            if not faiss_manager.add_document(keyword):
                raise Exception(f"키워드 추가 실패: {keyword}")
        
        add_time = time.time() - start_time
        print(f"⏱️ 추가 시간: {add_time:.2f}초")
        
        # 검색 성능 테스트
        print("🔍 검색 성능 테스트...")
        start_time = time.time()
        
        for keyword in test_keywords:
            results = faiss_manager.search_similar(keyword, n_results=3)
            print(f"  '{keyword}' 검색 결과: {len(results)}개")
        
        search_time = time.time() - start_time
        print(f"⏱️ 검색 시간: {search_time:.2f}초")
        
        # 최종 문서 수 확인
        final_count = faiss_manager.get_document_count()
        print(f"📊 최종 문서 수: {final_count}")
        
        if final_count != len(test_keywords):
            raise Exception(f"문서 수 불일치: 예상 {len(test_keywords)}, 실제 {final_count}")
        
        faiss_manager.cleanup()
        print("✅ 성능 테스트 완료")
        return True
        
    except Exception as e:
        print(f"❌ 성능 테스트 실패: {str(e)}")
        import traceback
        traceback.print_exc()
        return False
        
    finally:
        # 임시 디렉토리 정리
        try:
            shutil.rmtree(temp_dir)
            print(f"🗑️ 임시 디렉토리 정리: {temp_dir}")
        except Exception as e:
            print(f"⚠️ 임시 디렉토리 정리 실패: {str(e)}")

if __name__ == "__main__":
    print("🚀 FAISS 매니저 모듈 테스트 시작")
    print(f"📅 테스트 시작 시간: {datetime.now()}")
    
    # 모든 테스트 실행
    tests = [
        test_faiss_manager,
        test_create_harmful_content_embedding,
        test_error_handling,
        test_performance
    ]
    
    passed = 0
    total = len(tests)
    
    for test_func in tests:
        try:
            if test_func():
                passed += 1
        except Exception as e:
            print(f"❌ 테스트 실행 중 오류: {str(e)}")
    
    print("\n" + "=" * 50)
    print(f"📊 테스트 결과: {passed}/{total} 통과")
    print("=" * 50)
    
    if passed == total:
        print("🎉 모든 테스트 통과!")
    else:
        print("❌ 일부 테스트 실패")
        sys.exit(1) 