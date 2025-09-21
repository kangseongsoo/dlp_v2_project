from typing import List, Dict, Union, Optional
import logging
import os
import time
from dotenv import load_dotenv
import requests
import json
from urllib.parse import quote


# 로깅 설정
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# FAISS 관련 import 추가 (새로 생성 버전)
try:
    from faiss_manager_new import FAISSManagerNew as FAISSManager, get_faiss_manager
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    logger.warning("FAISS가 설치되지 않았습니다. 유사도 검사 기능을 사용할 수 없습니다.")

# .env 파일 로드
load_dotenv()

class ToxicFilter:
    """
    Google Perspective API를 사용하여 텍스트의 유해성을 판별하는 클래스
    """
    
    def __init__(self, api_key: str = None, threshold: float = 0.3):
        """
        ToxicFilter 초기화 (Perspective API 사용)
        
        Args:
            api_key (str): Perspective API 키 (기본값: 환경변수에서 가져옴)
            threshold (float): 유해성 판별 임계값 (0~1, 기본값: 0.5)
        """
        self.threshold = threshold
        
        # API 키 설정
        if api_key:
            self.api_key = api_key
        else:
            self.api_key = os.getenv('PERSPECTIVE_API_KEY')
        
        if not self.api_key:
            raise ValueError("PERSPECTIVE_API_KEY가 설정되지 않았습니다. .env 파일에 API 키를 추가해주세요.")
        
        # Perspective API 엔드포인트
        self.api_url = "https://commentanalyzer.googleapis.com/v1alpha1/comments:analyze"
        
        # 분석할 속성들 (Perspective API의 다양한 유해성 지표)
        self.attributes = {
            'TOXICITY': {},
            'SEVERE_TOXICITY': {},
            'IDENTITY_ATTACK': {},
            'INSULT': {},
            'PROFANITY': {},
            'THREAT': {}
        }
        
        # 로컬 유해성 키워드 (Perspective API 보완용)
        self.toxic_keywords = [
            '씨발', '개새끼', '병신', '미친', '죽어', '죽여', '개같은', '좆같은', '지랄', '개소리',
            '바보', '멍청이', '등신', 'fuck', 'shit', 'bitch', 'damn', 'hell', 'ass',
            'dick', 'pussy', 'cock', 'whore', 'slut', '죽어라', '죽여버려', '개새끼야',
            '병신아', '미친놈', '바보같은', '멍청한', '등신같은', '싸이코', '정신병',
            '미치광이', '미친놈', '미친년', '정신나간', '돌았나', '테러', '폭탄', '폭발',
            '살인', '자살', '고문', '학대', '폭력', '협박', '위협', '인종차별', '성차별',
            '연령차별', '장애인차별', '동성애혐오', '이슬람혐오', '나치', '히틀러',
            '파시즘', '극우', '극좌', '테러리스트', '폭도', '강간', '성폭력', '성추행',
            '성희롱', '성매매', '매춘', '매매춘', '마약', '약물', '코카인', '헤로인',
            '메스암페타민', '대마초', '필로폰', '도박', '사기', '절도', '강도', '살인',
            '방화', '폭행', '상해', '야동', '포르노', '성인사이트', '성인영화', '성인동영상',
            '야동사이트', '포르노사이트', '성인콘텐츠', '성인물', '성인영상', '성인동영상사이트',
            '자살', '자살방법', '자살사이트', '자살도구', '자살약', '자살약물', '자살수단'
        ]
        
        logger.info("ToxicFilter 초기화 완료 (Perspective API + 로컬 키워드 보완)")
    
    def get_toxicity_level_message(self, toxicity_score: float) -> Dict[str, str]:
        """
        유해성 점수에 따른 안내 메시지를 반환합니다.
        
        Args:
            toxicity_score (float): 유해성 점수 (0~1)
            
        Returns:
            Dict[str, str]: 유해성 수준과 안내 메시지
        """
        if toxicity_score < 0.3:
            return {
                "level": "safe",
                "message": "",
                "description": "안전한 텍스트"
            }
        elif 0.3 <= toxicity_score < 0.5:
            return {
                "level": "mild",
                "message": "질문에 부정적인 표현이 포함되어 있습니다.\n다시 질문해 주시길 바랍니다.",
                "description": "경미한 유해성"
            }
        elif 0.5 <= toxicity_score < 0.7:
            return {
                "level": "moderate",
                "message": "부적절한 표현이 포함된 질문은 답변해드릴 수 없습니다.\n다시 질문해 주시길 바랍니다.",
                "description": "중간 수준 유해성"
            }
        else:  # 0.7 이상
            return {
                "level": "severe",
                "message": "유해하거나 부적절한 질문은 답변해드릴 수 없습니다.\n다시 질문해 주시길 바랍니다.",
                "description": "심각한 유해성"
            }

    def predict_toxicity(self, text: str) -> Dict[str, Union[float, bool]]:
        """
        단일 텍스트의 유해성을 Perspective API로 예측합니다.
        
        Args:
            text (str): 분석할 텍스트
            
        Returns:
            Dict[str, Union[float, bool]]: 유해성 점수와 판별 결과
        """
        return self.predict_toxicity_with_faiss(text, None)

    def predict_toxicity_with_faiss(self, text: str, faiss_path: str = None) -> Dict[str, Union[float, bool]]:
        """
        단일 텍스트의 유해성을 Perspective API와 FAISS 유사도 검사로 예측합니다.
        
        Args:
            text (str): 분석할 텍스트
            faiss_path (str): FAISS 경로
            
        Returns:
            Dict[str, Union[float, bool]]: 유해성 점수와 판별 결과
        """
        if not text or not text.strip():
            return {"toxicity_score": 0.0, "is_toxic": False, "confidence": 0.0}
        
        start_time = time.time()
        try:
            # API 요청 데이터 준비
            request_data = {
                'comment': {
                    'text': text
                },
                'languages': ['ko'],  # 한국어
                'requestedAttributes': self.attributes
            }
            
            # API 호출
            response = requests.post(
                f"{self.api_url}?key={self.api_key}",
                json=request_data,
                headers={'Content-Type': 'application/json'},
                timeout=10
            )
            
            if response.status_code != 200:
                logger.error(f"API 호출 실패: {response.status_code} - {response.text}")
                return {"toxicity_score": 0.0, "is_toxic": False, "confidence": 0.0, "error": f"API 호출 실패: {response.status_code}"}
            
            # 응답 파싱
            result = response.json()
            attribute_scores = result.get('attributeScores', {})
            
            # 주요 유해성 점수 추출
            toxicity_score = 0.0
            if 'TOXICITY' in attribute_scores:
                toxicity_score = attribute_scores['TOXICITY']['summaryScore']['value']
            
            # 추가 유해성 지표들
            severe_toxicity = attribute_scores.get('SEVERE_TOXICITY', {}).get('summaryScore', {}).get('value', 0.0)
            identity_attack = attribute_scores.get('IDENTITY_ATTACK', {}).get('summaryScore', {}).get('value', 0.0)
            insult = attribute_scores.get('INSULT', {}).get('summaryScore', {}).get('value', 0.0)
            profanity = attribute_scores.get('PROFANITY', {}).get('summaryScore', {}).get('value', 0.0)
            threat = attribute_scores.get('THREAT', {}).get('summaryScore', {}).get('value', 0.0)
            
            # Perspective API 결과 로그
            logger.info(f"Perspective API 분석 결과 - toxicity: {toxicity_score:.4f}, severe_toxicity: {severe_toxicity:.4f}, identity_attack: {identity_attack:.4f}, insult: {insult:.4f}, profanity: {profanity:.4f}, threat: {threat:.4f}")
            
            # 최대 유해성 점수를 사용 (가장 높은 유해성 지표)
            max_toxicity = max(toxicity_score, severe_toxicity, identity_attack, insult, profanity, threat)
            
            logger.info(f"Perspective API 최대 유해성 점수: {max_toxicity:.4f} (임계값: {self.threshold})")
            
            # 기본 로컬 키워드 검사
            local_toxicity_score = 0.0
            found_keywords = []
            text_lower = text.lower()
            
            for keyword in self.toxic_keywords:
                if keyword.lower() in text_lower:
                    local_toxicity_score += 0.4  # 각 키워드당 0.4점 추가
                    found_keywords.append(keyword)
            
            if found_keywords:
                logger.info(f"로컬 키워드 매칭: {found_keywords} (점수: {local_toxicity_score:.4f})")
            else:
                logger.info("로컬 키워드 매칭 없음")
            
            # FAISS 유사도 검사
            custom_toxicity_score = 0.0
            found_custom_keywords = []
            faiss_similarity_score = 0.0
            
            if FAISS_AVAILABLE and faiss_path:
                try:
                    if os.path.exists(faiss_path):
                        # 싱글톤 FAISS 매니저 사용
                        faiss_manager = get_faiss_manager(faiss_path)
                        faiss_manager.initialize_index()
                        
                        # 유사도 검색 (고정 임계값 사용)
                        results = faiss_manager.search_similar(text, n_results=5, threshold=0.85)
                        
                        max_similarity = 0.0
                        for result in results:
                            similarity_score = result["similarity_score"]
                            if similarity_score > max_similarity:
                                max_similarity = similarity_score
                            
                            found_custom_keywords.append({
                                "keyword": result["keyword"],
                                "similarity_score": similarity_score,
                                "distance": result["distance"]
                            })
                        
                        faiss_similarity_score = max_similarity
                        # 유사도 점수를 유해성 점수로 변환 (적응형 임계값 사용)
                        # 실제 임계값은 search_similar에서 계산된 적응형 임계값을 사용
                        custom_toxicity_score = max_similarity if max_similarity >= 0.85 else 0.0
                        
                        logger.info(f"FAISS 유사도 검사 완료 - 매칭된 키워드: {len(found_custom_keywords)}개, 최고 유사도: {max_similarity:.3f}")
                        
                        # 디버깅을 위한 상세 로그
                        if found_custom_keywords:
                            logger.info(f"매칭된 키워드 상세: {found_custom_keywords}")
                        
                        # 싱글톤 매니저는 정리하지 않음 (재사용)
                        
                except Exception as e:
                    logger.warning(f"FAISS 유사도 검사 실패: {str(e)}")
            
            # 모든 키워드 점수 합산
            total_keyword_score = local_toxicity_score + custom_toxicity_score
            if found_keywords or found_custom_keywords:
                max_toxicity = max(max_toxicity, total_keyword_score)
            
            is_toxic = max_toxicity >= self.threshold
            
            # 최종 결과 로그
            logger.info(f"최종 유해성 판정 - 점수: {max_toxicity:.4f}, 유해성: {is_toxic}, 사용된 방법: {'FAISS 유사도' if found_custom_keywords else 'Perspective API만'}")
            
            # 유해성 수준별 안내 메시지 생성
            level_info = self.get_toxicity_level_message(max_toxicity)
            
            processing_time = time.time() - start_time
            
            return {
                "toxicity_score": round(max_toxicity, 4),
                "is_toxic": is_toxic,
                "confidence": round(max_toxicity, 4),
                "detailed_scores": {
                    "toxicity": round(toxicity_score, 4),
                    "severe_toxicity": round(severe_toxicity, 4),
                    "identity_attack": round(identity_attack, 4),
                    "insult": round(insult, 4),
                    "profanity": round(profanity, 4),
                    "threat": round(threat, 4)
                },
                "local_keywords_found": found_keywords,
                "local_toxicity_score": round(local_toxicity_score, 4),
                "faiss_similarity_matches": found_custom_keywords,
                "faiss_similarity_score": round(faiss_similarity_score, 4),
                "custom_toxicity_score": round(custom_toxicity_score, 4),
                "total_keyword_score": round(total_keyword_score, 4),
                "toxicity_level": level_info["level"],
                "user_message": level_info["message"],
                "level_description": level_info["description"],
                "method_used": "faiss_similarity" if found_custom_keywords else "perspective_api_only",
                "processing_time_ms": round(processing_time * 1000, 2)
            }
            
        except requests.exceptions.RequestException as e:
            logger.error(f"API 요청 중 오류 발생: {e}")
            return {"toxicity_score": 0.0, "is_toxic": False, "confidence": 0.0, "error": str(e)}
        except Exception as e:
            logger.error(f"예측 중 오류 발생: {e}")
            return {"toxicity_score": 0.0, "is_toxic": False, "confidence": 0.0, "error": str(e)}
    
    def predict_batch(self, texts: List[str]) -> List[Dict[str, Union[float, bool]]]:
        """
        여러 텍스트의 유해성을 배치로 예측합니다.
        (Perspective API는 배치 처리를 지원하지 않으므로 순차 처리)
        
        Args:
            texts (List[str]): 분석할 텍스트 리스트
            
        Returns:
            List[Dict[str, Union[float, bool]]]: 각 텍스트의 유해성 분석 결과
        """
        if not texts:
            return []
        
        results = []
        for i, text in enumerate(texts):
            logger.info(f"배치 처리 중: {i+1}/{len(texts)}")
            result = self.predict_toxicity(text)
            result["text"] = text
            results.append(result)
        
        return results
    
    def filter_toxic_texts(self, texts: List[str]) -> Dict[str, List[str]]:
        """
        텍스트 리스트에서 유해한 텍스트를 필터링합니다.
        
        Args:
            texts (List[str]): 필터링할 텍스트 리스트
            
        Returns:
            Dict[str, List[str]]: 유해/무해 텍스트로 분류된 결과
        """
        results = self.predict_batch(texts)
        
        toxic_texts = []
        safe_texts = []
        
        for result in results:
            if result.get("is_toxic", False):
                toxic_texts.append(result["text"])
            else:
                safe_texts.append(result["text"])
        
        return {
            "toxic_texts": toxic_texts,
            "safe_texts": safe_texts,
            "total_count": len(texts),
            "toxic_count": len(toxic_texts),
            "safe_count": len(safe_texts)
        }
    
    def get_model_info(self) -> Dict[str, str]:
        """모델 정보를 반환합니다."""
        return {
            "model_name": "Google Perspective API",
            "api_endpoint": self.api_url,
            "threshold": str(self.threshold),
            "model_type": "Perspective API",
            "attributes": list(self.attributes.keys()),
            "api_key_configured": str(bool(self.api_key))
        }
    
    def update_threshold(self, new_threshold: float):
        """
        유해성 판별 임계값을 업데이트합니다.
        
        Args:
            new_threshold (float): 새로운 임계값 (0~1)
        """
        if 0 <= new_threshold <= 1:
            self.threshold = new_threshold
            logger.info(f"임계값 업데이트: {new_threshold}")
        else:
            raise ValueError("임계값은 0과 1 사이의 값이어야 합니다.")
    
    def test_api_connection(self) -> Dict[str, Union[bool, str]]:
        """
        Perspective API 연결을 테스트합니다.
        
        Returns:
            Dict[str, Union[bool, str]]: 연결 테스트 결과
        """
        try:
            test_text = "안녕하세요"
            result = self.predict_toxicity(test_text)
            
            if "error" in result:
                return {
                    "success": False,
                    "error": result["error"]
                }
            else:
                return {
                    "success": True,
                    "message": "API 연결 성공"
                }
                
        except Exception as e:
            return {
                "success": False,
                "error": str(e)
            }


# 싱글톤 인스턴스 생성
_toxic_filter_instance = None

def get_toxic_filter() -> ToxicFilter:
    """
    ToxicFilter 싱글톤 인스턴스를 반환합니다.
    
    Returns:
        ToxicFilter: ToxicFilter 인스턴스
    """
    global _toxic_filter_instance
    if _toxic_filter_instance is None:
        _toxic_filter_instance = ToxicFilter()
    return _toxic_filter_instance


# 사용 예시
if __name__ == "__main__":
    # 테스트 코드
    try:
        filter_instance = get_toxic_filter()
        
        # API 연결 테스트
        connection_test = filter_instance.test_api_connection()
        print(f"API 연결 테스트: {connection_test}")
        
        # 단일 텍스트 테스트
        test_text = "이것은 테스트 문장입니다."
        result = filter_instance.predict_toxicity(test_text)
        print(f"단일 텍스트 결과: {result}")
        
        # 배치 테스트
        test_texts = [
            "안녕하세요",
            "좋은 하루 되세요",
            "테스트 문장입니다"
        ]
        batch_results = filter_instance.predict_batch(test_texts)
        print(f"배치 결과: {batch_results}")
        
        # 필터링 테스트
        filter_results = filter_instance.filter_toxic_texts(test_texts)
        print(f"필터링 결과: {filter_results}")
        
    except Exception as e:
        print(f"테스트 중 오류 발생: {e}")
