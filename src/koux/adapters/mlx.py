"""Apple Silicon 인프로세스 MLX 백엔드 (`mlx-lm`, Ollama·외부 서버 불필요).

`uv pip install 'koux[mlx]'`로 선택 설치한다. 코어 의존성에는 포함되지 않는다.
"""

from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path
from typing import Any

from koux.adapters.base import AdapterError, ModelAdapter, set_last_usage
from koux.config import Settings

DEFAULT_MLX_MODEL = "KYUNGYONG/kanana-1.5-8b-instruct-2505-mlx-4Bit"


def _format_chat_prompt(tokenizer: Any, messages: list[dict]) -> str:
    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    try:
        return tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
    except TypeError:
        return tokenizer.apply_chat_template(messages, **kwargs)


class MlxAdapter(ModelAdapter):
    """Apple Silicon Metal GPU에서 `mlx_lm` 모델을 직접 실행하는 어댑터."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.model = settings.model
        self.adapter_path: Path | None = settings.mlx_adapter_path
        self.name = f"mlx:{self.model}"
        self.last_usage: dict[str, int] | None = None
        self._loaded_model: Any = None
        self._tokenizer: Any = None
        self._generate_fn: Any = None
        self._make_sampler_fn: Any = None
        self._lock_loop: asyncio.AbstractEventLoop | None = None
        self._lock: asyncio.Lock | None = None

    def _get_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if self._lock is None or self._lock_loop is not loop:
            self._lock = asyncio.Lock()
            self._lock_loop = loop
        return self._lock

    def _ensure_loaded(self) -> None:
        if self._loaded_model is not None and self._tokenizer is not None:
            return
        try:
            from mlx_lm import generate as mlx_generate
            from mlx_lm import load as mlx_load
            from mlx_lm.sample_utils import make_sampler
        except ImportError as e:
            raise AdapterError(
                "mlx-lm이 설치되어 있지 않아요. Apple Silicon 환경에서 `uv pip install 'koux[mlx]'`로 설치하세요."
            ) from e

        adapter_str: str | None = None
        if self.adapter_path is not None:
            resolved = self.adapter_path.expanduser()
            if not resolved.exists():
                raise AdapterError(f"MLX LoRA 어댑터 경로를 찾을 수 없어요: {resolved}")
            adapter_str = str(resolved)

        try:
            model_obj, tokenizer = mlx_load(self.model, adapter_path=adapter_str)
        except Exception as e:
            raise AdapterError(f"MLX 모델 로드 실패 ({self.model}): {e}") from e

        self._loaded_model = model_obj
        self._tokenizer = tokenizer
        self._generate_fn = mlx_generate
        self._make_sampler_fn = make_sampler

    def _generate_sync(
        self, messages: list[dict], temperature: float, max_tokens: int
    ) -> tuple[str, dict[str, int] | None]:
        self._ensure_loaded()
        prompt = _format_chat_prompt(self._tokenizer, messages)
        sampler = self._make_sampler_fn(temp=float(temperature))
        out = self._generate_fn(
            self._loaded_model,
            self._tokenizer,
            prompt=prompt,
            max_tokens=max_tokens,
            sampler=sampler,
            verbose=False,
        ) or ""
        usage: dict[str, int] | None = None
        try:
            encode = getattr(self._tokenizer, "encode", None)
            if callable(encode):
                p_tok = len(encode(prompt))
                c_tok = len(encode(out))
                usage = {
                    "prompt_tokens": p_tok,
                    "completion_tokens": c_tok,
                    "total_tokens": p_tok + c_tok,
                }
        except Exception:
            usage = None
        return out, usage

    async def generate(
        self, messages: list[dict], *, temperature: float, max_tokens: int, json_mode: bool = False
    ) -> str:
        self.last_usage = None
        set_last_usage(None)
        # Metal GPU 명령 버퍼 충돌을 막기 위해 프로세스 내 직렬 실행
        async with self._get_lock():
            try:
                out, usage = await asyncio.to_thread(self._generate_sync, messages, temperature, max_tokens)
            except AdapterError:
                raise
            except Exception as e:
                raise AdapterError(f"MLX 추론 오류 ({self.model}): {e}") from e
        self.last_usage = usage
        set_last_usage(usage)
        return out or ""

    async def health(self) -> tuple[bool, str]:
        if importlib.util.find_spec("mlx_lm") is None:
            return False, "mlx-lm not installed — run: uv pip install 'koux[mlx]'"
        if self.adapter_path is not None:
            resolved = self.adapter_path.expanduser()
            if not resolved.exists():
                return False, f"MLX adapter not found: {resolved}"
        if self.model.startswith(("/", ".", "~")):
            model_path = Path(self.model).expanduser()
            if not model_path.exists():
                return False, f"local MLX model not found: {model_path}"
        suffix = f" + {self.adapter_path.name}" if self.adapter_path else ""
        return True, f"ready (local mlx: {self.model}{suffix})"

    async def close(self) -> None:
        self._loaded_model = None
        self._tokenizer = None
        self._generate_fn = None
        self._make_sampler_fn = None
