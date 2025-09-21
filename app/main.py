from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Dict, List, Optional, Any
import logging
import uvicorn
from dotenv import load_dotenv
from normalize import TextNormalizer
from toxic_filter import get_toxic_filter
from pii_ner_no_name import mask_sensitive_text, analyze_sensitive_text
from config import Config

# FAISS 매니저 정리를 위한 import
try:
    from faiss_manager_new import cleanup_faiss_manager, get_cache_status
    FAISS_CLEANUP_AVAILABLE = True
except ImportError:
    FAISS_CLEANUP_AVAILABLE = False
import os

# .env 파일 로드
load_dotenv()

# 로깅 설정
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# FastAPI 앱 초기화
app = FastAPI(
    title="DLP API",
    description="민감정보/유해정보 필터링 API",
    version="1.0.0"
)

# CORS 설정
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic 모델
class NormalizeRequest(BaseModel):
    text: str

class PIIRequest(BaseModel):
    text: str

class ToxicFilterRequest(BaseModel):
    text: str
    upload_dir: Optional[str] = None  #  유해성 필터링 사용자 정의 임베딩디비 폴더명

class HarmfulContentEmbeddingRequest(BaseModel):
    upload_dir: str
    harmful_content_keyword: str  # 구분자로 분리된 키워드들 (세미콜론, 쉼표, 줄바꿈)

# 텍스트 정규화기 초기화
text_normalizer = TextNormalizer()

@app.get("/")
async def root():
    """API 상태 확인"""
    return {"message": "DLP API is running", "version": "1.0.0"}

@app.post("/normalize", response_model=Dict)
async def normalize_text(request: NormalizeRequest):
    """LLM 기반 텍스트 정규화 테스트용, 텍스트 정규화만 수행"""
    try:
        logger.info(f"정규화 요청: {request.text[:50]}...")
        
        normalized_text = await text_normalizer.normalize(request.text)
        
        return {
            "original_text": request.text,
            "normalized_text": normalized_text,
            "success": True
        }
    except Exception as e:
        logger.error(f"정규화 오류: {str(e)}")
        raise HTTPException(status_code=500, detail=f"정규화 처리 중 오류 발생: {str(e)}")

@app.post("/toxic_filter", response_model=Dict) 
async def toxic_filter(request: ToxicFilterRequest):
    """고급 변형 패턴 탐지 - 유해성 탐지 (ChromaDB 유사도 검사 지원)"""
    try:
        logger.info(f"유해성 탐지 요청: {request.text[:50]}...")
        
        # FAISS 유사도 검사를 위한 경로 처리
        faiss_path = None
        if request.upload_dir:
            # upload_dir을 FAISS 경로로 변환
            faiss_path = Config.vdb_path + request.upload_dir
            logger.info(f"FAISS 경로 설정: {faiss_path}")
        
        # 유해성 탐지 (FAISS 유사도 검사 포함)
        toxic_filter = get_toxic_filter()
        toxicity_result = toxic_filter.predict_toxicity_with_faiss(request.text, faiss_path)
        
        # 결과 판단
        is_toxic = toxicity_result.get("is_toxic", False)
        toxicity_score = toxicity_result.get("toxicity_score", 0.0)
        method_used = toxicity_result.get("method_used", "perspective_api_only")
        processing_time = toxicity_result.get("processing_time_ms", 0.0)
        
        # 로그에 toxicity_detected와 toxicity_score 추가
        logger.info(f"유해성 탐지 결과 - toxicity_detected: {is_toxic}, toxicity_score: {toxicity_score}, method: {method_used}, processing_time: {processing_time}ms")
        
        # 상세 로그 (디버깅용)
        if is_toxic:
            logger.warning(f"유해성 텍스트 감지됨 - 점수: {toxicity_score}, 텍스트: {request.text[:100]}...")
            if method_used == "faiss_similarity":
                faiss_matches = toxicity_result.get("faiss_similarity_matches", [])
                if faiss_matches:
                    logger.warning(f"매칭된 유해 키워드: {[match.get('keyword', '') for match in faiss_matches]}")
        else:
            logger.info(f"안전한 텍스트 - 점수: {toxicity_score}")
        
        return {
            "original_text": request.text,
            "toxicity_detected": is_toxic,
            "toxicity_score": toxicity_score,
            "toxicity_details": toxicity_result,
            "upload_dir_used": request.upload_dir,
            "method_used": method_used,
            "success": True
        }
    except Exception as e:
        logger.error(f"고급 변형 패턴 탐지 오류: {str(e)}")
        raise HTTPException(status_code=500, detail=f"고급 변형 패턴 탐지 처리 중 오류 발생: {str(e)}")

@app.post("/detect_pii", response_model=Dict)
async def detect_pii(request: PIIRequest):
    """개인정보 탐지 및 마스킹 API"""
    try:
        logger.info(f"개인정보 탐지 요청: {request.text[:50]}...")
        
        # 개인정보 분석 수행
        analysis_result = analyze_sensitive_text(request.text)
        
        # 로그에 개인정보 감지 여부 추가
        logger.info(f"개인정보 탐지 결과 - is_sensitive: {analysis_result['is_sensitive']}, total_entities: {analysis_result['total_entities']}")
        
        # 상세 로그 (디버깅용)
        if analysis_result['is_sensitive']:
            logger.warning(f"개인정보 감지됨 - 총 {analysis_result['total_entities']}개, 텍스트: {request.text[:100]}...")
        else:
            logger.info(f"개인정보 미감지")
        
        return {
            "original_text": request.text,
            "masked_text": analysis_result["masked_text"],
            "masked_parts_text": analysis_result["masked_parts_text"],
            "is_sensitive": analysis_result["is_sensitive"],
            "total_entities": analysis_result["total_entities"],
            "confidence_score": analysis_result["confidence_score"],
            "entities": analysis_result["entities"],
            "success": True
        }
        
    except Exception as e:
        logger.error(f"개인정보 탐지 오류: {str(e)}")
        raise HTTPException(status_code=500, detail=f"개인정보 탐지 처리 중 오류 발생: {str(e)}")

@app.post("/detect_pii_only", response_model=Dict)
async def detect_pii_only(request: PIIRequest):
    """개인정보 탐지만 수행하는 API (마스킹 없음)"""
    try:
        logger.info(f"개인정보 탐지 전용 요청: {request.text[:50]}...")
        
        # pii_ner_no_name 모듈에서 직접 탐지 함수 호출
        from pii_ner_no_name import get_pii_filter_no_name
        
        # PII 필터 인스턴스 가져오기
        pii_filter = get_pii_filter_no_name()
        
        # 개인정보 탐지만 수행 (마스킹 없음)
        detected_entities = pii_filter.detect_pii(request.text)
        
        # 탐지 결과를 딕셔너리로 변환
        entities_info = []
        for entity in detected_entities:
            entities_info.append({
                "entity_type": entity.entity_type,
                "text": entity.text,
                "start": entity.start,
                "end": entity.end,
                "score": entity.score
            })
        
        # 결과 판단
        total_entities = len(detected_entities)
        confidence_score = max([entity.score for entity in detected_entities]) if detected_entities else 0.0
        is_sensitive = total_entities > 0
        
        # 로그에 개인정보 감지 여부 추가
        logger.info(f"개인정보 탐지 전용 결과 - is_sensitive: {is_sensitive}, total_entities: {total_entities}")
        
        # 상세 로그 (디버깅용)
        if is_sensitive:
            logger.warning(f"개인정보 감지됨 (탐지 전용) - 총 {total_entities}개, 텍스트: {request.text[:100]}...")
            for entity in detected_entities:
                logger.warning(f"  - {entity.entity_type}: {entity.text} (점수: {entity.score:.2f}, 위치: {entity.start}-{entity.end})")
        else:
            logger.info(f"개인정보 미감지 (탐지 전용)")
        
        return {
            "original_text": request.text,
            "is_sensitive": is_sensitive,
            "total_entities": total_entities,
            "confidence_score": confidence_score,
            "entities": entities_info,
            "success": True
        }
        
    except Exception as e:
        logger.error(f"개인정보 탐지 전용 오류: {str(e)}")
        raise HTTPException(status_code=500, detail=f"개인정보 탐지 전용 처리 중 오류 발생: {str(e)}")
    

@app.post("/harmful_content_embedding", response_model=Dict)
async def harmful_content_embedding(request: HarmfulContentEmbeddingRequest):
    """유해 콘텐츠 임베딩 API (구분자로 분리된 키워드들 처리)"""
    try:
        # 로그 메시지 수정 (빈값 처리)
        keyword_preview = request.harmful_content_keyword[:100] if request.harmful_content_keyword else "(빈값)"
        logger.info(f"유해 콘텐츠 임베딩 요청 - upload_dir: {request.upload_dir}, keyword: {keyword_preview}...")
        upload_dir_path = Config.vdb_path + request.upload_dir
        
        # 업로드 디렉토리 생성 (존재하지 않으면)
        if not os.path.exists(upload_dir_path):
            os.makedirs(upload_dir_path, exist_ok=True)
            logger.info(f"업로드 디렉토리 생성됨: {upload_dir_path}")
        
        # 키워드 검증 - 빈값도 허용 (빈 인덱스 생성)
        if request.harmful_content_keyword is None:
            request.harmful_content_keyword = ""
        
        # FAISS 매니저 모듈 사용 (새로 생성 버전 - 배치 처리)
        from faiss_manager_new import create_harmful_content_embedding_new
        
        # 유해 콘텐츠 임베딩 생성 (배치 처리)
        result = create_harmful_content_embedding_new(upload_dir_path, request.harmful_content_keyword)
        
        # 결과 메시지 생성
        added_count = result.get("added_count", 0)
        skipped_count = result.get("skipped_count", 0)
        total_keywords = result.get("total_keywords", 0)
        
        if added_count > 0:
            message = f"{added_count}개의 유해 콘텐츠 키워드가 추가되었습니다."
            if skipped_count > 0:
                message += f" ({skipped_count}개는 중복으로 건너뜀)"
        elif skipped_count > 0:
            message = f"모든 키워드가 이미 존재하여 추가되지 않았습니다. ({skipped_count}개 건너뜀)"
        else:
            message = "추가할 유해 콘텐츠 키워드가 없습니다."
        
        return {
            "success": True,
            "message": message,
            "total_keywords": total_keywords,
            "added_count": added_count,
            "skipped_count": skipped_count,
            "index_info": result.get("index_info", {})
        }
        
    except HTTPException:
        logger.error("HTTPException 발생")
        raise
    except Exception as e:
        logger.error(f"유해 콘텐츠 임베딩 오류: {str(e)}")
        logger.error(f"오류 상세 정보: {type(e).__name__}: {str(e)}")
        logger.error(f"오류 발생 위치: {e.__traceback__.tb_frame.f_code.co_filename}:{e.__traceback__.tb_lineno}")
        raise HTTPException(status_code=500, detail=f"유해 콘텐츠 임베딩 처리 중 오류 발생: {str(e)}")


@app.get("/health")
async def health_check():
    """헬스 체크"""
    import time
    return {"status": "healthy", "timestamp": time.time()}


@app.get("/cache_status")
async def get_faiss_cache_status():
    """FAISS 매니저 캐시 상태 확인"""
    try:
        if FAISS_CLEANUP_AVAILABLE:
            cache_status = get_cache_status()
            return {
                "success": True,
                "cache_status": cache_status
            }
        else:
            return {
                "success": False,
                "error": "FAISS 캐시 기능을 사용할 수 없습니다."
            }
    except Exception as e:
        logger.error(f"캐시 상태 확인 오류: {str(e)}")
        return {
            "success": False,
            "error": str(e)
        }


if __name__ == "__main__":
    try:
        logger.info("DLP API 서버 시작")
        uvicorn.run(app, host="0.0.0.0", port=10700)
    except KeyboardInterrupt:
        logger.info("서버 종료 요청됨 (Ctrl+C)")
    except Exception as e:
        logger.error(f"서버 실행 중 오류 발생: {str(e)}")
        logger.error(f"오류 상세 정보: {type(e).__name__}: {str(e)}")
    finally:
        # FAISS 매니저 리소스 정리
        if FAISS_CLEANUP_AVAILABLE:
            try:
                cleanup_faiss_manager()
                logger.info("FAISS 매니저 리소스 정리 완료")
            except Exception as e:
                logger.error(f"FAISS 매니저 정리 중 오류: {str(e)}")
        
        logger.info("DLP API 서버 종료")
