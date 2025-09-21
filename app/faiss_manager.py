import os
import logging
import json
import pickle
import numpy as np
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime
import openai
from dotenv import load_dotenv

# .env 파일 로드
load_dotenv()

logger = logging.getLogger(__name__)

class FAISSManager:
    """FAISS 기반 임베딩 관리 클래스 (누적 버전)"""
    
    def __init__(self, persist_directory: str):
        """
        FAISS 매니저 초기화
        
        Args:
            persist_directory (str): FAISS 저장 디렉토리 경로
        """
        self.persist_directory = persist_directory
        self.index = None
        self.documents = []
        self.metadatas = []
        self.ids = []
        self.embedding_dimension = 1536  # OpenAI text-embedding-ada-002 차원
        self.index_file = os.path.join(persist_directory, "faiss_index.bin")
        self.metadata_file = os.path.join(persist_directory, "metadata.json")
        
        # OpenAI 클라이언트 초기화
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY 환경변수가 설정되지 않았습니다")
        
        self.openai_client = openai.OpenAI(api_key=api_key)
        
    def initialize_index(self) -> bool:
        """
        FAISS 인덱스 초기화 (누적 버전 - 기존 데이터 유지)
        
        Returns:
            bool: 초기화 성공 여부
        """
        try:
            logger.info(f"FAISS 인덱스 초기화: {self.persist_directory}")
            
            # 디렉토리가 없으면 생성
            if not os.path.exists(self.persist_directory):
                os.makedirs(self.persist_directory, exist_ok=True)
                logger.info(f"FAISS 디렉토리 생성됨: {self.persist_directory}")
            
            # 기존 인덱스 로드 시도
            if os.path.exists(self.index_file) and os.path.exists(self.metadata_file):
                logger.info("기존 FAISS 인덱스 로드 중...")
                self._load_index()
                logger.info(f"기존 인덱스 로드 완료: {len(self.documents)}개 문서")
            else:
                logger.info("새 FAISS 인덱스 생성 중...")
                self._create_new_index()
                logger.info("새 FAISS 인덱스 생성 완료")
            
            return True
            
        except Exception as e:
            logger.error(f"FAISS 인덱스 초기화 오류: {str(e)}")
            return False
    
    def _create_new_index(self):
        """새 FAISS 인덱스 생성"""
        import faiss
        
        # 간단한 Flat 인덱스 사용 (IVF는 훈련 데이터가 많이 필요함)
        self.index = faiss.IndexFlatIP(self.embedding_dimension)
        
        self.documents = []
        self.metadatas = []
        self.ids = []
    
    def _load_index(self):
        """기존 FAISS 인덱스 로드"""
        import faiss
        
        # FAISS 인덱스 로드
        self.index = faiss.read_index(self.index_file)
        
        # 메타데이터 로드
        with open(self.metadata_file, 'r', encoding='utf-8') as f:
            metadata_data = json.load(f)
            self.documents = metadata_data.get('documents', [])
            self.metadatas = metadata_data.get('metadatas', [])
            self.ids = metadata_data.get('ids', [])
    
    def _save_index(self):
        """FAISS 인덱스 저장"""
        import faiss
        
        # FAISS 인덱스 저장
        faiss.write_index(self.index, self.index_file)
        
        # 메타데이터 저장
        metadata_data = {
            'documents': self.documents,
            'metadatas': self.metadatas,
            'ids': self.ids
        }
        
        with open(self.metadata_file, 'w', encoding='utf-8') as f:
            json.dump(metadata_data, f, ensure_ascii=False, indent=2)
    
    def get_embedding(self, text: str) -> np.ndarray:
        """
        텍스트의 임베딩 벡터 생성
        
        Args:
            text (str): 임베딩할 텍스트
            
        Returns:
            np.ndarray: 임베딩 벡터
        """
        try:
            response = self.openai_client.embeddings.create(
                model="text-embedding-ada-002",
                input=text
            )
            
            embedding = response.data[0].embedding
            return np.array(embedding, dtype='float32').reshape(1, -1)
            
        except Exception as e:
            logger.error(f"임베딩 생성 오류: {str(e)}")
            raise
    
    def add_document(self, document: str, metadata: Dict = None, doc_id: str = None) -> bool:
        """
        문서 추가
        
        Args:
            document (str): 추가할 문서
            metadata (Dict): 메타데이터
            doc_id (str): 문서 ID
            
        Returns:
            bool: 추가 성공 여부
        """
        try:
            logger.info(f"문서 추가 시작: {document[:50]}...")
            
            if metadata is None:
                metadata = {"type": "harmful_keyword", "added_at": datetime.now().isoformat()}
            
            if doc_id is None:
                doc_id = f"harmful_keyword_{datetime.now().timestamp()}"
            
            # 임베딩 생성
            embedding = self.get_embedding(document)
            
            # FAISS 인덱스에 추가
            self.index.add(embedding)
            
            # 메타데이터 저장
            self.documents.append(document)
            self.metadatas.append(metadata)
            self.ids.append(doc_id)
            
            # 인덱스 저장
            self._save_index()
            
            logger.info("문서 추가 완료")
            return True
            
        except Exception as e:
            logger.error(f"문서 추가 오류: {str(e)}")
            return False
    
    def search_similar(self, query: str, n_results: int = 5, threshold: float = 0.3) -> List[Dict]:
        """
        유사한 문서 검색
        
        Args:
            query (str): 검색 쿼리
            n_results (int): 반환할 결과 수
            threshold (float): 유사도 임계값
            
        Returns:
            List[Dict]: 검색 결과
        """
        try:
            if len(self.documents) == 0:
                return []
            
            # 쿼리 임베딩 생성
            query_embedding = self.get_embedding(query)
            
            # FAISS 검색
            distances, indices = self.index.search(query_embedding, min(n_results, len(self.documents)))
            
            results = []
            for i, (distance, idx) in enumerate(zip(distances[0], indices[0])):
                if idx < len(self.documents):  # 유효한 인덱스인지 확인
                    similarity_score = 1 - distance
                    
                    if similarity_score >= threshold:
                        results.append({
                            "keyword": self.documents[idx],
                            "similarity_score": float(similarity_score),
                            "distance": float(distance),
                            "metadata": self.metadatas[idx],
                            "id": self.ids[idx]
                        })
            
            # 유사도 점수로 정렬
            results.sort(key=lambda x: x["similarity_score"], reverse=True)
            
            return results
            
        except Exception as e:
            logger.error(f"유사도 검색 오류: {str(e)}")
            return []
    
    def get_document_count(self) -> int:
        """
        저장된 문서 수 조회
        
        Returns:
            int: 문서 수
        """
        return len(self.documents)
    
    def get_index_info(self) -> Dict:
        """
        인덱스 정보 조회
        
        Returns:
            Dict: 인덱스 정보
        """
        try:
            return {
                "document_count": len(self.documents),
                "embedding_dimension": self.embedding_dimension,
                "index_type": "FlatIP",
                "persist_directory": self.persist_directory,
                "status": "active"
            }
        except Exception as e:
            logger.error(f"인덱스 정보 조회 오류: {str(e)}")
            return {
                "document_count": 0,
                "embedding_dimension": self.embedding_dimension,
                "index_type": "FlatIP",
                "persist_directory": self.persist_directory,
                "status": "error"
            }
    
    def cleanup(self):
        """리소스 정리"""
        try:
            if self.index:
                self.index = None
            logger.info("FAISS 매니저 리소스 정리 완료")
        except Exception as e:
            logger.error(f"리소스 정리 오류: {str(e)}")


def create_harmful_content_embedding(upload_dir: str, harmful_content_keyword: str) -> Dict:
    """
    유해 콘텐츠 임베딩 생성 및 저장 (누적 버전)
    
    Args:
        upload_dir (str): 업로드 디렉토리
        harmful_content_keyword (str): 유해 콘텐츠 키워드
        
    Returns:
        Dict: 임베딩 결과
    """
    faiss_manager = None
    
    try:
        logger.info(f"유해 콘텐츠 임베딩 시작 - upload_dir: {upload_dir}, keyword: {harmful_content_keyword}")
        
        # FAISS 매니저 초기화
        faiss_manager = FAISSManager(upload_dir)
        
        # 인덱스 초기화
        if not faiss_manager.initialize_index():
            raise Exception("FAISS 인덱스 초기화 실패")
        
        # 문서 추가
        if not faiss_manager.add_document(harmful_content_keyword):
            raise Exception("FAISS 문서 추가 실패")
        
        # 결과 생성
        index_info = faiss_manager.get_index_info()
        
        result = {
            "index_type": index_info["index_type"],
            "document_count": index_info["document_count"],
            "last_added_keyword": harmful_content_keyword,
            "upload_dir": upload_dir,
            "faiss_path": upload_dir,
            "status": "completed"
        }
        
        logger.info(f"유해 콘텐츠 임베딩 완료: {result}")
        return result
        
    except Exception as e:
        logger.error(f"유해 콘텐츠 임베딩 오류: {str(e)}")
        raise
        
    finally:
        if faiss_manager:
            faiss_manager.cleanup() 