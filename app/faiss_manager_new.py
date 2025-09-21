import os
import logging
import json
import numpy as np
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime
import openai
from dotenv import load_dotenv

# .env 파일 로드
load_dotenv()

logger = logging.getLogger(__name__)

# FAISS 매니저 LRU 캐시 (최대 5개 인스턴스 유지)
_faiss_manager_instances = {}
_faiss_manager_access_times = {}  # 마지막 접근 시간 추적
MAX_INSTANCES = 5  # 최대 유지할 인스턴스 수

class FAISSManagerNew:
    """새로 생성되는 FAISS 기반 임베딩 관리 클래스 (누적되지 않음)"""
    
    def __init__(self, persist_directory: str):
        """
        FAISS 매니저 초기화 (새로 생성)
        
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
        FAISS 인덱스 초기화 (기존 인덱스 로드 또는 새로 생성)
        
        Returns:
            bool: 초기화 성공 여부
        """
        try:
            logger.info(f"FAISS 인덱스 초기화: {self.persist_directory}")
            
            # 디렉토리가 없으면 생성
            if not os.path.exists(self.persist_directory):
                os.makedirs(self.persist_directory, exist_ok=True)
                logger.info(f"FAISS 디렉토리 생성됨: {self.persist_directory}")
            
            # 기존 인덱스가 있으면 로드, 없으면 새로 생성
            if os.path.exists(self.index_file) and os.path.exists(self.metadata_file):
                logger.info("기존 FAISS 인덱스 로드 중...")
                if self._load_existing_index():
                    logger.info(f"기존 인덱스 로드 완료: {len(self.documents)}개 문서")
                    return True
                else:
                    logger.warning("기존 인덱스 로드 실패, 새로 생성합니다.")
            
            # 새 인덱스 생성
            logger.info("새 FAISS 인덱스 생성 중...")
            self._create_new_index()
            logger.info("새 FAISS 인덱스 생성 완료")
            
            return True
            
        except Exception as e:
            logger.error(f"FAISS 인덱스 초기화 오류: {str(e)}")
            return False
    
    def initialize_index_force_new(self) -> bool:
        """
        FAISS 인덱스 강제 초기화 (기존 파일 삭제 후 새로 생성)
        
        Returns:
            bool: 초기화 성공 여부
        """
        try:
            logger.info(f"FAISS 인덱스 강제 초기화: {self.persist_directory}")
            
            # 디렉토리가 없으면 생성
            if not os.path.exists(self.persist_directory):
                os.makedirs(self.persist_directory, exist_ok=True)
                logger.info(f"FAISS 디렉토리 생성됨: {self.persist_directory}")
            
            # 기존 파일 강제 삭제
            if os.path.exists(self.index_file):
                os.remove(self.index_file)
                logger.info("기존 인덱스 파일 삭제됨")
            
            if os.path.exists(self.metadata_file):
                os.remove(self.metadata_file)
                logger.info("기존 메타데이터 파일 삭제됨")
            
            # 새 인덱스 생성
            logger.info("새 FAISS 인덱스 생성 중...")
            self._create_new_index()
            logger.info("새 FAISS 인덱스 생성 완료")
            
            return True
            
        except Exception as e:
            logger.error(f"FAISS 인덱스 강제 초기화 오류: {str(e)}")
            return False
    
    def _create_new_index(self):
        """새 FAISS 인덱스 생성"""
        import faiss
        
        # 코사인 유사도를 위한 정규화된 내적 인덱스 사용
        self.index = faiss.IndexFlatIP(self.embedding_dimension)
        
        self.documents = []
        self.metadatas = []
        self.ids = []
    
    def _load_existing_index(self) -> bool:
        """기존 FAISS 인덱스 로드"""
        try:
            import faiss
            
            # FAISS 인덱스 로드
            self.index = faiss.read_index(self.index_file)
            
            # 메타데이터 로드
            with open(self.metadata_file, 'r', encoding='utf-8') as f:
                metadata_data = json.load(f)
            
            self.documents = metadata_data.get('documents', [])
            self.metadatas = metadata_data.get('metadatas', [])
            self.ids = metadata_data.get('ids', [])
            
            logger.info(f"기존 인덱스 로드 완료: {len(self.documents)}개 문서")
            return True
            
        except Exception as e:
            logger.error(f"기존 인덱스 로드 실패: {str(e)}")
            return False
    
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
        텍스트의 임베딩 벡터 생성 (정규화 포함)
        
        Args:
            text (str): 임베딩할 텍스트
            
        Returns:
            np.ndarray: 정규화된 임베딩 벡터
        """
        try:
            response = self.openai_client.embeddings.create(
                model="text-embedding-ada-002",
                input=text
            )
            
            embedding = response.data[0].embedding
            embedding_array = np.array(embedding, dtype='float32').reshape(1, -1)
            
            # L2 정규화 (코사인 유사도를 위해)
            norm = np.linalg.norm(embedding_array, axis=1, keepdims=True)
            normalized_embedding = embedding_array / norm
            
            return normalized_embedding
            
        except Exception as e:
            logger.error(f"임베딩 생성 오류: {str(e)}")
            raise
    
    def get_embeddings_batch(self, texts: List[str]) -> np.ndarray:
        """
        여러 텍스트의 임베딩 벡터를 배치로 생성 (정규화 포함)
        
        Args:
            texts (List[str]): 임베딩할 텍스트 리스트
            
        Returns:
            np.ndarray: 정규화된 임베딩 벡터들 (shape: [len(texts), embedding_dimension])
        """
        try:
            if not texts:
                return np.array([])
            
            logger.info(f"배치 임베딩 생성 시작: {len(texts)}개 텍스트")
            
            response = self.openai_client.embeddings.create(
                model="text-embedding-ada-002",
                input=texts
            )
            
            embeddings = []
            for data in response.data:
                embedding = data.embedding
                embeddings.append(embedding)
            
            embedding_array = np.array(embeddings, dtype='float32')
            
            # L2 정규화 (코사인 유사도를 위해)
            norm = np.linalg.norm(embedding_array, axis=1, keepdims=True)
            normalized_embeddings = embedding_array / norm
            
            logger.info(f"배치 임베딩 생성 완료: {len(texts)}개")
            return normalized_embeddings
            
        except Exception as e:
            logger.error(f"배치 임베딩 생성 오류: {str(e)}")
            raise
    
    def add_document(self, document: str, metadata: Dict = None, doc_id: str = None) -> bool:
        """
        문서 추가 (중복 제거 포함)
        
        Args:
            document (str): 추가할 문서
            metadata (Dict): 메타데이터
            doc_id (str): 문서 ID
            
        Returns:
            bool: 추가 성공 여부
        """
        try:
            logger.info(f"문서 추가 시작: {document[:50]}...")
            
            # 중복 검사
            if document in self.documents:
                logger.warning(f"중복 문서 발견, 추가하지 않음: {document[:50]}...")
                return True  # 중복이어도 성공으로 처리
            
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
    
    def add_documents_batch(self, documents: List[str]) -> Dict[str, int]:
        """
        여러 문서를 배치로 추가 (빠른 방식)
        
        Args:
            documents (List[str]): 추가할 문서 리스트
            
        Returns:
            Dict[str, int]: 추가 결과 (added_count, skipped_count)
        """
        try:
            logger.info(f"배치 문서 추가 시작: {len(documents)}개 문서")
            
            # 1. 중복 제거
            unique_docs = []
            skipped_count = 0
            
            for doc in documents:
                if doc.strip() and doc not in self.documents:
                    unique_docs.append(doc)
                else:
                    skipped_count += 1
            
            if not unique_docs:
                logger.info("추가할 문서가 없습니다.")
                return {"added_count": 0, "skipped_count": skipped_count}
            
            logger.info(f"중복 제거 후 추가할 문서: {len(unique_docs)}개")
            
            # 2. 배치 임베딩 생성 (한 번의 API 호출)
            embeddings = self.get_embeddings_batch(unique_docs)
            
            # 3. FAISS 인덱스에 한 번에 추가
            self.index.add(embeddings)
            
            # 4. 메타데이터 추가
            current_time = datetime.now()
            for i, doc in enumerate(unique_docs):
                metadata = {"type": "harmful_keyword", "added_at": current_time.isoformat()}
                doc_id = f"harmful_keyword_{current_time.timestamp()}_{i}"
                
                self.documents.append(doc)
                self.metadatas.append(metadata)
                self.ids.append(doc_id)
            
            # 5. 한 번만 저장
            self._save_index()
            
            added_count = len(unique_docs)
            logger.info(f"배치 문서 추가 완료: {added_count}개 추가, {skipped_count}개 건너뜀")
            
            return {"added_count": added_count, "skipped_count": skipped_count}
            
        except Exception as e:
            logger.error(f"배치 문서 추가 오류: {str(e)}")
            return {"added_count": 0, "skipped_count": len(documents)}
    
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
                logger.warning("검색할 문서가 없습니다.")
                return []
            
            logger.info(f"유사도 검색 시작 - 쿼리: '{query}', 임계값: {threshold}, 문서 수: {len(self.documents)}")
            
            # 쿼리 임베딩 생성
            query_embedding = self.get_embedding(query)
            
            # FAISS 검색
            distances, indices = self.index.search(query_embedding, min(n_results, len(self.documents)))
            
            logger.info(f"FAISS 검색 결과 - distances: {distances[0]}, indices: {indices[0]}")
            
            results = []
            for i, (distance, idx) in enumerate(zip(distances[0], indices[0])):
                if idx < len(self.documents):  # 유효한 인덱스인지 확인
                    # 코사인 유사도 (IndexFlatIP는 정규화된 벡터의 내적을 사용)
                    # 내적 값이 1에 가까울수록 유사도 높음
                    similarity_score = max(0, min(1, distance))  # 0~1 범위로 제한
                    
                    logger.info(f"문서 {idx}: '{self.documents[idx]}' - 거리: {distance:.4f}, 유사도: {similarity_score:.4f}")
                    
                    if similarity_score >= threshold:
                        results.append({
                            "keyword": self.documents[idx],
                            "similarity_score": float(similarity_score),
                            "distance": float(distance),
                            "metadata": self.metadatas[idx],
                            "id": self.ids[idx]
                        })
                        logger.info(f"임계값 통과: '{self.documents[idx]}' (유사도: {similarity_score:.4f})")
                    else:
                        logger.info(f"임계값 미달: '{self.documents[idx]}' (유사도: {similarity_score:.4f} < {threshold})")
            
            # 유사도 점수로 정렬
            results.sort(key=lambda x: x["similarity_score"], reverse=True)
            
            logger.info(f"유사도 검색 완료 - 매칭된 결과: {len(results)}개")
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
                "index_type": "FlatIP_New",
                "persist_directory": self.persist_directory,
                "status": "active",
                "mode": "new_generation"
            }
        except Exception as e:
            logger.error(f"인덱스 정보 조회 오류: {str(e)}")
            return {
                "document_count": 0,
                "embedding_dimension": self.embedding_dimension,
                "index_type": "FlatIP_New",
                "persist_directory": self.persist_directory,
                "status": "error",
                "mode": "new_generation"
            }
    
    def cleanup(self):
        """리소스 정리"""
        try:
            if self.index:
                self.index = None
            logger.info("FAISS 매니저 리소스 정리 완료")
        except Exception as e:
            logger.error(f"리소스 정리 오류: {str(e)}")


def get_faiss_manager(persist_directory: str) -> 'FAISSManagerNew':
    """
    FAISS 매니저 LRU 캐시 인스턴스를 반환합니다.
    
    Args:
        persist_directory (str): FAISS 저장 디렉토리 경로
        
    Returns:
        FAISSManagerNew: FAISS 매니저 인스턴스
    """
    global _faiss_manager_instances, _faiss_manager_access_times
    import time
    
    current_time = time.time()
    
    # 기존 인스턴스가 있으면 접근 시간 업데이트
    if persist_directory in _faiss_manager_instances:
        _faiss_manager_access_times[persist_directory] = current_time
        logger.debug(f"기존 FAISS 매니저 인스턴스 재사용: {persist_directory}")
        return _faiss_manager_instances[persist_directory]
    
    # 새 인스턴스 생성 전에 LRU 정리 수행
    _cleanup_lru_cache()
    
    # 새 인스턴스 생성
    _faiss_manager_instances[persist_directory] = FAISSManagerNew(persist_directory)
    _faiss_manager_access_times[persist_directory] = current_time
    logger.info(f"새 FAISS 매니저 인스턴스 생성: {persist_directory}")
    
    return _faiss_manager_instances[persist_directory]


def _cleanup_lru_cache():
    """
    LRU 캐시 정리 - 가장 오래된 인스턴스들을 제거
    """
    global _faiss_manager_instances, _faiss_manager_access_times
    
    if len(_faiss_manager_instances) < MAX_INSTANCES:
        return  # 최대 개수에 도달하지 않았으면 정리하지 않음
    
    # 접근 시간이 가장 오래된 순서로 정렬
    sorted_instances = sorted(
        _faiss_manager_access_times.items(),
        key=lambda x: x[1]  # 접근 시간으로 정렬
    )
    
    # 가장 오래된 인스턴스들을 제거 (최대 개수 유지)
    instances_to_remove = len(_faiss_manager_instances) - MAX_INSTANCES + 1
    
    for i in range(instances_to_remove):
        if i < len(sorted_instances):
            oldest_directory = sorted_instances[i][0]
            
            # 인스턴스 정리
            if oldest_directory in _faiss_manager_instances:
                try:
                    _faiss_manager_instances[oldest_directory].cleanup()
                    logger.info(f"LRU 캐시에서 오래된 인스턴스 제거: {oldest_directory}")
                except Exception as e:
                    logger.error(f"인스턴스 정리 중 오류 ({oldest_directory}): {str(e)}")
                
                # 딕셔너리에서 제거
                del _faiss_manager_instances[oldest_directory]
                del _faiss_manager_access_times[oldest_directory]


def cleanup_faiss_manager(persist_directory: str = None):
    """
    FAISS 매니저 인스턴스를 정리합니다.
    
    Args:
        persist_directory (str): 정리할 디렉토리 경로 (None이면 모든 인스턴스 정리)
    """
    global _faiss_manager_instances
    
    if persist_directory is None:
        # 모든 인스턴스 정리
        for directory, manager in _faiss_manager_instances.items():
            try:
                manager.cleanup()
                logger.info(f"FAISS 매니저 정리 완료: {directory}")
            except Exception as e:
                logger.error(f"FAISS 매니저 정리 오류 ({directory}): {str(e)}")
        _faiss_manager_instances.clear()
    else:
        # 특정 인스턴스만 정리
        if persist_directory in _faiss_manager_instances:
            try:
                _faiss_manager_instances[persist_directory].cleanup()
                del _faiss_manager_instances[persist_directory]
                logger.info(f"FAISS 매니저 정리 완료: {persist_directory}")
            except Exception as e:
                logger.error(f"FAISS 매니저 정리 오류 ({persist_directory}): {str(e)}")


def get_cache_status() -> Dict:
    """
    FAISS 매니저 캐시 상태를 반환합니다.
    
    Returns:
        Dict: 캐시 상태 정보
    """
    global _faiss_manager_instances, _faiss_manager_access_times
    import time
    
    current_time = time.time()
    cache_info = []
    
    for directory, access_time in _faiss_manager_access_times.items():
        age_minutes = (current_time - access_time) / 60
        cache_info.append({
            "directory": directory,
            "last_access_minutes_ago": round(age_minutes, 2),
            "instance_exists": directory in _faiss_manager_instances
        })
    
    return {
        "total_instances": len(_faiss_manager_instances),
        "max_instances": MAX_INSTANCES,
        "cache_usage_percent": round((len(_faiss_manager_instances) / MAX_INSTANCES) * 100, 1),
        "instances": cache_info
    }


def create_harmful_content_embedding_new(upload_dir: str, harmful_content_keyword: str) -> Dict:
    """
    유해 콘텐츠 임베딩 생성 및 저장 (새로 생성) - 배치 처리 사용
    
    Args:
        upload_dir (str): 업로드 디렉토리
        harmful_content_keyword (str): 유해 콘텐츠 키워드 (구분자로 분리된 키워드들)
        
    Returns:
        Dict: 임베딩 결과
    """
    faiss_manager = None
    
    try:
        logger.info(f"유해 콘텐츠 임베딩 시작 (새로 생성) - upload_dir: {upload_dir}, keyword: {harmful_content_keyword}")
        
        # FAISS 매니저 초기화
        faiss_manager = FAISSManagerNew(upload_dir)
        
        # 인덱스 초기화 (기존 파일 삭제 후 새로 생성)
        if not faiss_manager.initialize_index_force_new():
            raise Exception("FAISS 인덱스 초기화 실패")
        
        # 키워드 분리 (세미콜론, 쉼표, 줄바꿈, 마침표로 분리)
        import re
        
        # 빈값 처리
        if not harmful_content_keyword or not harmful_content_keyword.strip():
            keywords = []
            logger.info("빈 키워드로 빈 인덱스 생성")
        else:
            keywords = re.split(r'[;,;\n.]+', harmful_content_keyword)
            keywords = [k.strip() for k in keywords if k.strip()]  # 공백 제거 및 빈 문자열 필터링
            logger.info(f"분리된 키워드 수: {len(keywords)}개")
        
        # 배치로 문서 추가 (빠른 방식)
        batch_result = faiss_manager.add_documents_batch(keywords)
        added_count = batch_result["added_count"]
        skipped_count = batch_result["skipped_count"]
        
        # 결과 생성
        index_info = faiss_manager.get_index_info()
        
        result = {
            "index_type": index_info["index_type"],
            "document_count": index_info["document_count"],
            "total_keywords": len(keywords),
            "added_count": added_count,
            "skipped_count": skipped_count,
            "upload_dir": upload_dir,
            "faiss_path": upload_dir,
            "status": "completed",
            "mode": "batch_generation"
        }
        
        logger.info(f"유해 콘텐츠 임베딩 완료 (새로 생성): {result}")
        return result
        
    except Exception as e:
        logger.error(f"유해 콘텐츠 임베딩 오류: {str(e)}")
        raise
        
    finally:
        if faiss_manager:
            faiss_manager.cleanup()


def create_harmful_content_embedding_batch(upload_dir: str, harmful_content_keywords: List[str]) -> Dict:
    """
    유해 콘텐츠 임베딩 생성 및 저장 (배치 처리)
    
    Args:
        upload_dir (str): 업로드 디렉토리
        harmful_content_keywords (List[str]): 유해 콘텐츠 키워드 리스트
        
    Returns:
        Dict: 임베딩 결과
    """
    faiss_manager = None
    
    try:
        logger.info(f"유해 콘텐츠 임베딩 시작 (배치 처리) - upload_dir: {upload_dir}, keywords_count: {len(harmful_content_keywords)}")
        
        # FAISS 매니저 초기화
        faiss_manager = FAISSManagerNew(upload_dir)
        
        # 인덱스 초기화 (기존 파일 삭제 후 새로 생성)
        if not faiss_manager.initialize_index_force_new():
            raise Exception("FAISS 인덱스 초기화 실패")
        
        # 배치로 문서 추가
        added_count = 0
        skipped_count = 0
        
        for keyword in harmful_content_keywords:
            if faiss_manager.add_document(keyword):
                added_count += 1
            else:
                skipped_count += 1
                logger.warning(f"키워드 추가 실패: {keyword}")
        
        # 결과 생성
        index_info = faiss_manager.get_index_info()
        
        result = {
            "index_type": index_info["index_type"],
            "document_count": index_info["document_count"],
            "total_keywords": len(harmful_content_keywords),
            "added_keywords": added_count,
            "skipped_keywords": skipped_count,
            "upload_dir": upload_dir,
            "faiss_path": upload_dir,
            "status": "completed",
            "mode": "batch_generation"
        }
        
        logger.info(f"유해 콘텐츠 임베딩 완료 (배치 처리): {result}")
        return result
        
    except Exception as e:
        logger.error(f"유해 콘텐츠 임베딩 오류: {str(e)}")
        raise
        
    finally:
        if faiss_manager:
            faiss_manager.cleanup() 