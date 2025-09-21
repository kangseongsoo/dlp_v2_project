"""
Presidio DLP API 설정 파일
"""

import os
from typing import Dict, Any

# 기본 설정
DEFAULT_CONFIG = {
    "language": "ko",
    "threshold": 0.5,
    "enable_custom_patterns": True,
    "enable_logging": True,
    "log_level": "INFO"
}

# 한국어 NER 모델 설정 (현재 사용하지 않음)
# KOREAN_NER_CONFIG = {
#     "model_to_presidio_entity_mapping": {
#         "PERSON": "PERSON",
#         "ORG": "ORGANIZATION", 
#         "LOC": "LOCATION",
#         "DATE": "DATE_TIME",
#         "TIME": "DATE_TIME",
#         "MONEY": "MONEY",
#         "PERCENT": "PERCENT",
#         "QUANTITY": "QUANTITY",
#         "CARDINAL": "CARDINAL",
#         "ORDINAL": "ORDINAL",
#         "FAC": "LOCATION",
#         "GPE": "LOCATION",
#         "PRODUCT": "PRODUCT",
#         "EVENT": "EVENT",
#         "WORK_OF_ART": "WORK_OF_ART",
#         "LAW": "LAW",
#         "LANGUAGE": "LANGUAGE"
#     },
#     "low_score_entity_names": ["CARDINAL", "ORDINAL", "QUANTITY", "PERCENT"],
#     "labels_to_ignore": ["OG", "QT", "DT", "LC"]
# }

# 한국어 커스텀 패턴 설정
KOREAN_CUSTOM_PATTERNS = {
    "korean_rrn": {
        "name": "korean_rrn",
        "regex": r"\d{6}-\d{7}",
        "score": 0.9,
        "entity": "KR_RRN"
    },
    "korean_phone": {
        "name": "korean_phone", 
        "regex": r"01[0-9][-]?\d{3,4}[-]?\d{4}",
        "score": 0.8,
        "entity": "KR_PHONE"
    },
    "korean_landline": {
        "name": "korean_landline",
        "regex": r"0[2-8][0-9]?[-]?\d{3,4}[-]?\d{4}",
        "score": 0.8,
        "entity": "KR_LANDLINE"
    },
    "korean_postal": {
        "name": "korean_postal",
        "regex": r"\b\d{3}-\d{3}\b(?!\d)",
        "score": 0.7,
        "entity": "KR_POSTAL"
    },
    "email_address": {
        "name": "email_address",
        "regex": r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
        "score": 0.9,
        "entity": "EMAIL_ADDRESS"
    },
    "korean_credit_card": {
        "name": "korean_credit_card",
        "regex": r"(?<!\d)\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}(?!\d)",
        "score": 0.95,
        "entity": "KR_CREDIT_CARD"
    },
    "korean_bank_account": {
        "name": "korean_bank_account", 
        "regex": r"(?:국민은행|우리은행|신한은행|하나은행|농협|기업은행|외환은행|시중은행|새마을금고|신협|우체국|카카오뱅크|토스뱅크|케이뱅크|우리)\s+\d{3,4}[-]?\d{2,4}[-]?\d{4,8}",
        "score": 0.8,
        "entity": "KR_BANK_ACCOUNT"
    },
    "korean_passport": {
        "name": "korean_passport",
        "regex": r"(?<![A-Za-z0-9])[A-Z]{1,3}\d{7,9}(?![A-Za-z0-9])",
        "score": 0.9,
        "entity": "KR_PASSPORT"
    },
    "korean_driver_license": {
        "name": "korean_driver_license",
        "regex": r"(?:(?:서울|부산|대구|인천|광주|대전|울산|세종|경기|강원|충북|충남|전북|전남|경북|경남|제주)\s+\d{2}[-]\d{6}[-]\d{2}|\d{2}[-]\d{2}[-]\d{6}[-]\d{2})",
        "score": 0.9,
        "entity": "KR_DRIVER_LICENSE"
    },
    "korean_health_insurance": {
        "name": "korean_health_insurance",
        "regex": r"건강보험.*?\d{6}[-]?\d{7}",
        "score": 0.9,
        "entity": "KR_HEALTH_INSURANCE"
    },
    # 주소 패턴은 제거 (일반적인 주소는 개인정보가 아님)
    # "korean_address": {
    #     "name": "korean_address",
    #     "regex": r"(?:주소|주소는|주소:|배송주소|배송주소:)\s*[가-힣\s]+(?:시|군|구|동|로|길|번지)[가-힣\s\d,]+",
    #     "score": 0.8,
    #     "entity": "KR_ADDRESS"
    # }
}

# 지원하는 엔티티 목록
SUPPORTED_ENTITIES = [
    "PERSON",           # 개인명
    "EMAIL_ADDRESS",    # 이메일 주소
    "PHONE_NUMBER",     # 전화번호
    "CREDIT_CARD",      # 신용카드번호
    "LOCATION",         # 위치정보
    "DATE_TIME",        # 날짜/시간
    "NRP",             # 국가/지역
    "MEDICAL_LICENSE",  # 의료 라이센스
    "US_SSN",          # 미국 SSN
    "US_PASSPORT",     # 미국 여권
    "US_DRIVER_LICENSE", # 미국 운전면허
    "CRYPTO",          # 암호화폐 주소
    "IP_ADDRESS",      # IP 주소
    "KR_RRN",          # 한국 주민등록번호
    "KR_PHONE",        # 한국 전화번호
    "KR_LANDLINE",     # 한국 일반전화
    "KR_POSTAL",        # 한국 우편번호
    "KR_CREDIT_CARD",  # 한국 신용카드번호
    "KR_BANK_ACCOUNT", # 한국 은행계좌번호
    "KR_PASSPORT",     # 한국 여권번호
    "KR_DRIVER_LICENSE", # 한국 운전면허번호
    "KR_HEALTH_INSURANCE", # 한국 건강보험번호
    "KR_ADDRESS"       # 한국 주소
]

def get_config() -> Dict[str, Any]:
    """
    환경변수에서 설정을 로드하고 기본값과 병합합니다.
    
    Returns:
        Dict[str, Any]: 설정 딕셔너리
    """
    config = DEFAULT_CONFIG.copy()
    
    # 환경변수에서 설정 로드
    if os.getenv("DLP_LANGUAGE"):
        config["language"] = os.getenv("DLP_LANGUAGE")
    
    if os.getenv("DLP_THRESHOLD"):
        try:
            config["threshold"] = float(os.getenv("DLP_THRESHOLD"))
        except ValueError:
            pass
    
    if os.getenv("DLP_ENABLE_CUSTOM_PATTERNS"):
        config["enable_custom_patterns"] = os.getenv("DLP_ENABLE_CUSTOM_PATTERNS").lower() == "true"
    
    if os.getenv("DLP_ENABLE_LOGGING"):
        config["enable_logging"] = os.getenv("DLP_ENABLE_LOGGING").lower() == "true"
    
    if os.getenv("DLP_LOG_LEVEL"):
        config["log_level"] = os.getenv("DLP_LOG_LEVEL")
    
    return config

# def get_korean_ner_config() -> Dict[str, Any]:
#     """
#     한국어 NER 모델 설정을 반환합니다.
#     
#     Returns:
#         Dict[str, Any]: 한국어 NER 설정
#     """
#     return KOREAN_NER_CONFIG

def get_korean_custom_patterns() -> Dict[str, Any]:
    """
    한국어 커스텀 패턴 설정을 반환합니다.
    
    Returns:
        Dict[str, Any]: 한국어 커스텀 패턴 설정
    """
    return KOREAN_CUSTOM_PATTERNS

def get_supported_entities() -> list:
    """
    지원하는 엔티티 목록을 반환합니다.
    
    Returns:
        list: 지원하는 엔티티 목록
    """
    return SUPPORTED_ENTITIES.copy() 

class Config:
    vdb_path = "./vdb/"
