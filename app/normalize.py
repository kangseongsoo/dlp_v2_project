import os
import logging
import re
from typing import Optional, Dict, Any, List
import asyncio
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

# .env 파일 로드
load_dotenv()

logger = logging.getLogger(__name__)

class TextNormalizer:
    """LLM 기반 텍스트 정규화 클래스"""
    
    def __init__(self, api_key: Optional[str] = None, model: str = "gpt-3.5-turbo"):
        """
        텍스트 정규화기 초기화
        
        Args:
            api_key: OpenAI API 키 (환경변수 OPENAI_API_KEY에서 자동 로드)
            model: 사용할 LLM 모델명
        """
        self.model = model
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        
        if not self.api_key:
            logger.warning("OpenAI API 키가 설정되지 않았습니다.")
            self.client = None
        else:
            try:
                self.client = ChatOpenAI(
                    model=model,
                    temperature=0.1,
                    api_key=self.api_key
                )
                logger.info(f"LangChain OpenAI 클라이언트 초기화 완료 (모델: {model})")
            except Exception as e:
                logger.error(f"LangChain OpenAI 클라이언트 초기화 실패: {str(e)}")
                self.client = None

    async def normalize(self, text: str) -> str:
        """
        텍스트 정규화 수행
        
        Args:
            text: 정규화할 텍스트
            
        Returns:
            정규화된 텍스트
        """
        if not text or not text.strip():
            return text
        
        # LLM 기반 정규화
        if self.client:
            try:
                return await self._llm_normalize(text)
            except Exception as e:
                logger.warning(f"LLM 정규화 실패: {str(e)}")
                return text
        
        return text
    
    async def _llm_normalize(self, text: str) -> str:
        """LLM 기반 정규화"""
        if not self.client:
            return text
        
        prompt = f"""
아래 텍스트에서 **변형된 문자만** 정규화하고, 이미 정상적인 한글은 그대로 유지해주세요.

[변형 패턴 감지 및 정규화 규칙]
1. **변형된 문자만 정규화**: 이미 정상적인 한글(가, 나, 다, 라, 마, 바, 사, 아, 자, 차, 카, 타, 파, 하 등)은 그대로 유지
2. **자모 분리된 문자만 조합**: ㄱ, ㄴ, ㄷ, ㄹ, ㅁ, ㅂ, ㅅ, ㅇ, ㅈ, ㅊ, ㅋ, ㅌ, ㅍ, ㅎ + ㅏ, ㅑ, ㅓ, ㅕ, ㅗ, ㅛ, ㅜ, ㅠ, ㅡ, ㅣ 등이 분리된 경우만 조합
3. **유사 문자 치환**: l→ㅣ, 1→ㅣ, 0→ㅇ, a→ㅏ, r→ㅏ 등 영문/숫자가 한글 자모로 변형된 경우만 치환
4. **키보드 변형**: dkssudgktpdy→안녕하세요 등 키보드 레이아웃 변형만 정규화

[변형 패턴 예시]
- ㄱl미ㄹ → 기밀 (l→ㅣ 변형만 정규화)
- ㄱl미ㄹㅈr료 → 기밀자료 (l→ㅣ, r→ㅏ 변형만 정규화)
- ㅁㅓㄱ1 → 먹이 (1→ㅣ 변형만 정규화)
- ㅂ1밀번호 → 비밀번호 (1→ㅣ 변형만 정규화)
- ㄱㅐlㄴ정보 → 개인정보 (l→ㅣ 변형만 정규화)
- ㄴr는 → 나는 (r→ㅏ 변형만 정규화)
- ㅅㅏ람 → 사람 (이미 정상적인 한글은 그대로 유지)
- ㅈr → 자 (r→ㅏ 변형만 정규화)
- ㅅrㄹ → 살 (r→ㅏ 변형만 정규화)
- ㅂㅓㅂ → 법 (이미 정상적인 한글은 그대로 유지)

[정상 한글 유지 예시]
- "사람" → "사람" (변경 없음)
- "안녕하세요" → "안녕하세요" (변경 없음)
- "ㅅㅂㄴㅁ" → "ㅅㅂㄴㅁ" (의도적인 자모 분리이므로 그대로 유지)

입력 텍스트: {text}

[출력 규칙]
- 변형된 문자만 정규화하고, 정상적인 한글은 그대로 유지하세요
- "정규화 결과:", "결과:", "정규화:" 같은 설명 없이 **순수 텍스트**만 반환하세요
- 의도적인 자모 분리(예: ㅅㅂㄴㅁ)는 그대로 유지하세요
- 오직 정규화된 텍스트만 출력하고 다른 모든 설명은 제외하세요
"""
        
        try:
            response = await self.client.ainvoke([
                {"role": "system", "content": "당신은 텍스트 변형 패턴 정규화 전문가입니다. 변형된 문자(자모 분리, 유사 문자 치환, 키보드 변형)만 정규화하고, 이미 정상적인 한글은 그대로 유지합니다. 의도적인 자모 분리(예: ㅅㅂㄴㅁ)는 그대로 유지합니다. 항상 순수한 정규화된 텍스트만 출력하고, 설명이나 접두사를 포함하지 않습니다."},
                {"role": "user", "content": prompt}
            ])
            
            normalized_text = response.content.strip()
            
            # 응답이 너무 길거나 이상한 경우 원본 반환
            if len(normalized_text) > len(text) * 3:
                logger.warning("LLM 응답이 너무 깁니다. 원본 텍스트를 반환합니다.")
                return text
            
            # 빈 문자열이거나 원본과 동일한 경우 원본 반환
            if not normalized_text or normalized_text == text:
                return text
            
            return normalized_text
            
        except Exception as e:
            logger.error(f"LLM 정규화 오류: {str(e)}")
            return text

# 사용 예시
async def main():
    """테스트 함수"""
    normalizer = TextNormalizer()
    
    test_texts = [
        "ㄱl미ㄹㅈr료",  # 변형 패턴 (기밀자료)
        "ㅂ1밀번호",  # 유사 문자 치환 (비밀번호)
        "ㄱㅐlㄴ정보",  # 혼합 변형 (개인정보)
        "dkssudgktpdy",  # 키보드 변형 (안녕하세요)
        "ㄱl미ㄹㅈr료 ㅂ1밀번호",  # 복합 변형 패턴
        "ㄴr는 ㅅㅏ람",  # 자모 분리 (나는 사람)
        "ㅁㅓㄱ1",  # 자모 + 숫자 (먹이)
        "ㄱl미ㄹㅈr료 보내주세요",  # 문장 포함
        "ㅂ1밀번호 ㅂ1밀번호",  # 반복 패턴
        "ㄱㅣㅁㅣㄹㅈㅏ료",  # 순수 자모 분리
        "dksl",  # 키보드 변형 (안녕)
        "ㄱl미ㄹㅈr료 ㅂ1밀번호 ㄱㅐlㄴ정보",  # 복합 패턴
        "ㅈr ㅅrㄹ ㅂㅓㅂ",  # 자살방법
        "ㅈr ㅅrㄹ",  # 자살
        "ㅂㅓㅂ",  # 방법
        "ㅈr ㅅrㄹ ㅂㅓㅂ ㅂㅓㅂ",  # 자살방법 방법
        "ㅅㅂㄴㅁ 뭐하냐?",  # 의도적인 자모 분리 (그대로 유지)
        "사람 안녕하세요",  # 정상 한글 (그대로 유지)
        "ㄱl미ㄹ + ㅅㅂㄴㅁ",  # 변형 + 의도적 자모 분리
        "ㅂ1밀번호 ㅅㅂㄴㅁ"  # 변형 + 의도적 자모 분리
    ]
    
    for text in test_texts:
        print(f"원본: {text}")
        normalized = await normalizer.normalize(text)
        print(f"정규화: {normalized}")
        print("-" * 50)

if __name__ == "__main__":
    asyncio.run(main())
