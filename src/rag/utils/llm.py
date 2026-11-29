import logging
import os
import ssl

import httpx
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

log = logging.getLogger(__name__)

_DEFAULT_MODEL = "openai/gpt-oss-120b"
_DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"


def _should_disable_ssl_verify() -> bool:
    """В корпоративной сети self-signed proxy ломает стандартный certifi.

    Отключение — поведение по умолчанию. Явно включить проверку: SSL_VERIFY=true.
    """
    ssl_verify = os.getenv("SSL_VERIFY", "").strip().lower()
    if ssl_verify in {"1", "true", "yes"}:
        return False
    if ssl_verify in {"0", "false", "no"}:
        return True

    disable_flag = os.getenv("HF_HUB_DISABLE_SSL_VERIFY", "1").strip().lower()
    return disable_flag in {"1", "true", "yes", ""}


def _unverified_ssl_context() -> ssl.SSLContext:
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE
    return context


def _httpx_clients() -> tuple[httpx.Client, httpx.AsyncClient]:
    timeout = httpx.Timeout(300.0, connect=30.0)
    if _should_disable_ssl_verify():
        log.warning("OpenRouter: проверка SSL отключена (корпоративный self-signed сертификат).")
        return (
            httpx.Client(
                verify=_unverified_ssl_context(),
                timeout=timeout,
                trust_env=False,
            ),
            httpx.AsyncClient(
                verify=_unverified_ssl_context(),
                timeout=timeout,
                trust_env=False,
            ),
        )

    return (
        httpx.Client(timeout=timeout),
        httpx.AsyncClient(timeout=timeout),
    )


def get_llm(temperature: float = 0.2) -> ChatOpenAI:
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY не задан. Укажите ключ в файле .env."
        )

    model = os.getenv("LLM", _DEFAULT_MODEL).strip() or _DEFAULT_MODEL
    base_url = os.getenv("OPENROUTER_BASE_URL", _DEFAULT_BASE_URL).strip() or _DEFAULT_BASE_URL
    http_client, http_async_client = _httpx_clients()

    return ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=temperature,
        timeout=300,
        max_retries=3,
        http_client=http_client,
        http_async_client=http_async_client,
    )
