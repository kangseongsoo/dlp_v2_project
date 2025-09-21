#!/usr/bin/env python3
"""
ChromaDB 디버깅 스크립트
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

def debug_chromadb():
    """ChromaDB 디버깅"""
    print("🔍 ChromaDB 디버깅 시작")
    
    # 1. ChromaDB 버전 확인
    try:
        import chromadb
        print(f"✅ ChromaDB 버전: {chromadb.__version__}")
    except Exception as e:
        print(f"❌ ChromaDB 임포트 오류: {str(e)}")
        return False
    
    # 2. 기본 ChromaDB 테스트 (임베딩 없이)
    print("\n📋 기본 ChromaDB 테스트 (임베딩 없이)")
    temp_dir = tempfile.mkdtemp(prefix="debug_chromadb_")
    print(f"📁 임시 디렉토리: {temp_dir}")
    
    try:
        from chromadb import Client, Settings
        
        # 클라이언트 생성
        print("1️⃣ ChromaDB 클라이언트 생성...")
        client = Client(Settings(
            persist_directory=temp_dir,
            anonymized_telemetry=False
        ))
        print("✅ 클라이언트 생성 완료")
        
        # 컬렉션 생성 (임베딩 함수 없이)
        print("2️⃣ 컬렉션 생성 (임베딩 함수 없이)...")
        collection = client.create_collection(name="test_collection")
        print("✅ 컬렉션 생성 완료")
        
        # 문서 추가 (임베딩 없이)
        print("3️⃣ 문서 추가 (임베딩 없이)...")
        collection.add(
            documents=["테스트 문서"],
            metadatas=[{"type": "test"}],
            ids=["test_1"]
        )
        print("✅ 문서 추가 완료")
        
        # 문서 조회
        print("4️⃣ 문서 조회...")
        result = collection.get()
        print(f"✅ 문서 조회 완료: {len(result['ids'])}개 문서")
        
        # 클라이언트 정리
        client = None
        print("✅ 기본 테스트 완료")
        
    except Exception as e:
        print(f"❌ 기본 테스트 오류: {str(e)}")
        return False
    finally:
        try:
            shutil.rmtree(temp_dir)
            print(f"🗑️ 임시 디렉토리 정리: {temp_dir}")
        except Exception as e:
            print(f"⚠️ 임시 디렉토리 정리 실패: {str(e)}")
    
    # 3. OpenAI 임베딩 함수 테스트
    print("\n🔗 OpenAI 임베딩 함수 테스트")
    try:
        from chromadb.utils import embedding_functions
        
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            print("❌ OPENAI_API_KEY가 설정되지 않음")
            return False
        
        print("1️⃣ OpenAI 임베딩 함수 생성...")
        openai_ef = embedding_functions.OpenAIEmbeddingFunction(
            api_key=api_key,
            model_name="text-embedding-ada-002"
        )
        print("✅ OpenAI 임베딩 함수 생성 완료")
        
        # 임베딩 테스트
        print("2️⃣ 임베딩 생성 테스트...")
        embeddings = openai_ef(["테스트 텍스트"])
        print(f"✅ 임베딩 생성 완료: {len(embeddings)}개 벡터, 각각 {len(embeddings[0])}차원")
        
    except Exception as e:
        print(f"❌ OpenAI 임베딩 함수 테스트 오류: {str(e)}")
        return False
    
    # 4. 통합 테스트 (간단한 버전)
    print("\n🔗 통합 테스트 (간단한 버전)")
    temp_dir2 = tempfile.mkdtemp(prefix="debug_integration_")
    print(f"📁 임시 디렉토리: {temp_dir2}")
    
    try:
        from chromadb import Client, Settings
        from chromadb.utils import embedding_functions
        
        # 클라이언트 생성
        client = Client(Settings(
            persist_directory=temp_dir2,
            anonymized_telemetry=False
        ))
        
        # 임베딩 함수 생성
        openai_ef = embedding_functions.OpenAIEmbeddingFunction(
            api_key=os.getenv("OPENAI_API_KEY"),
            model_name="text-embedding-ada-002"
        )
        
        # 컬렉션 생성
        print("1️⃣ 임베딩 컬렉션 생성...")
        collection = client.create_collection(
            name="test_embedding_collection",
            embedding_function=openai_ef
        )
        print("✅ 임베딩 컬렉션 생성 완료")
        
        # 문서 추가 (타임아웃 없이)
        print("2️⃣ 문서 추가 (타임아웃 없이)...")
        collection.add(
            documents=["테스트 유해 콘텐츠 키워드"],
            metadatas=[{"type": "harmful_keyword"}],
            ids=["harmful_keyword_1"]
        )
        print("✅ 문서 추가 완료")
        
        # 문서 조회
        print("3️⃣ 문서 조회...")
        result = collection.get()
        print(f"✅ 문서 조회 완료: {len(result['ids'])}개 문서")
        
        print("✅ 통합 테스트 완료")
        
    except Exception as e:
        print(f"❌ 통합 테스트 오류: {str(e)}")
        print(f"오류 타입: {type(e).__name__}")
        import traceback
        traceback.print_exc()
        return False
    finally:
        try:
            shutil.rmtree(temp_dir2)
            print(f"🗑️ 임시 디렉토리 정리: {temp_dir2}")
        except Exception as e:
            print(f"⚠️ 임시 디렉토리 정리 실패: {str(e)}")
    
    print("\n🎉 모든 디버깅 테스트 완료!")
    return True

if __name__ == "__main__":
    success = debug_chromadb()
    sys.exit(0 if success else 1) 