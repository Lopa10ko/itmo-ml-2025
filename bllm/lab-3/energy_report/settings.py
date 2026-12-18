import httpx
from langchain_openai import ChatOpenAI
from pydantic import AnyHttpUrl, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_ignore_empty=True, extra="ignore", hide_input_in_errors=True)

    llm_base_url: AnyHttpUrl
    itmo_llm_token: SecretStr
    llm_model: str = "qwen3.8-27b"
    llm_temperature: float = Field(0, ge=0, le=2)
    llm_timeout_seconds: float = Field(300, gt=0)
    llm_max_tokens: int = Field(8192, gt=0)

    def model(self, client: httpx.Client):
        return ChatOpenAI(
            base_url=str(self.llm_base_url), api_key=self.itmo_llm_token, model=self.llm_model,
            temperature=self.llm_temperature, timeout=self.llm_timeout_seconds,
            max_completion_tokens=self.llm_max_tokens, max_retries=0, use_responses_api=False,
            http_client=client, extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
