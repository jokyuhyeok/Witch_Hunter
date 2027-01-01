import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

# 모델을 바꿀 때는 이 파일(또는 .env)만 고치면 된다
MODEL_MAIN = os.getenv("OPENAI_MODEL_MAIN", "gpt-6-luna")    # NPC 대사, 게임 설정 생성
MODEL_LIGHT = os.getenv("OPENAI_MODEL_LIGHT", "gpt-6-luna")  # 그 외
REASONING = os.getenv("OPENAI_REASONING_EFFORT", "none")


def make_llm(model: str, temperature: float) -> ChatOpenAI:
    return ChatOpenAI(
        model=model,
        # 추론을 켜면 temperature는 1만 허용된다
        temperature=temperature if REASONING == "none" else 1,
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        model_kwargs={"reasoning_effort": REASONING},
    )
