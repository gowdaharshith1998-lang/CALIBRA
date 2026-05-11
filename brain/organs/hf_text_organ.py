"""Hugging Face-backed text generation/coding organ."""

from __future__ import annotations

from .base import OrganHealth


_HF_LOAD_ERROR = (
    "Hugging Face dependencies are missing. Install them with:\n"
    "  pip install torch transformers"
)


class HuggingFaceTextOrgan:
    """Lazy-loading Hugging Face text/chat organ.

    This class is dependency-light by design: imports happen only when the
    first generation call occurs.
    """

    def __init__(
        self,
        model_id: str,
        *,
        name: str | None = None,
        capabilities: set[str] | None = None,
        trust_remote_code: bool = False,
        torch_dtype: str = "auto",
        device_map: str = "auto",
        do_sample: bool = False,
    ) -> None:
        self.model_id = model_id
        self.name = name or model_id.replace("/", "_").replace("-", "_")
        self.capabilities = capabilities or set()
        self.trust_remote_code = trust_remote_code
        self.torch_dtype = torch_dtype
        self.device_map = device_map
        self._do_sample_default = do_sample
        self._tokenizer = None
        self._model = None

    # ------------------------------ internals ------------------------------

    def _require_transformers(self):
        try:
            import torch  # noqa: F401
            from transformers import AutoTokenizer, AutoModelForCausalLM
        except ImportError as exc:
            raise RuntimeError(_HF_LOAD_ERROR) from exc
        return AutoTokenizer, AutoModelForCausalLM

    def _load(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return

        AutoTokenizer, AutoModelForCausalLM = self._require_transformers()
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_id,
            trust_remote_code=self.trust_remote_code,
        )
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            torch_dtype=self.torch_dtype,
            device_map=self.device_map,
            trust_remote_code=self.trust_remote_code,
        )
        self._model.eval()

    def _decode(self, input_ids) -> str:
        if self._tokenizer is None:
            raise RuntimeError("Tokenizer is not loaded")
        tokens = list(input_ids)
        return self._tokenizer.decode(tokens, skip_special_tokens=True).strip()

    def _as_prompt_tokens(self, prompt: str, *, add_special_tokens: bool = True):
        if self._tokenizer is None:
            raise RuntimeError("Tokenizer is not loaded")
        inputs = self._tokenizer(prompt, return_tensors="pt", add_special_tokens=add_special_tokens)
        return inputs

    def _shape_len(self, tensor) -> int:
        if isinstance(tensor, (list, tuple)):
            if not tensor:
                return 0
            if isinstance(tensor[0], (list, tuple)):
                return len(tensor[0])
            return len(tensor)
        shape = tensor.shape
        if isinstance(shape, int):
            if not shape:
                return 0
            return int(shape)
        if isinstance(shape, tuple) and len(shape) > 1:
            return int(shape[1])
        if isinstance(shape, list) and len(shape) >= 2:
            return int(shape[1])
        raise ValueError(f"Unsupported token shape: {shape!r}")

    def _model_device(self):
        if self._model is None:
            return None
        try:
            return getattr(self._model, "device", None)
        except Exception:
            return None

    def _move_inputs_to_model_device(self, inputs):
        device = self._model_device()
        if device is None:
            return inputs

        if hasattr(inputs, "to"):
            try:
                return inputs.to(device)
            except Exception:
                return inputs

        if isinstance(inputs, dict):
            moved = {}
            for key, value in inputs.items():
                if hasattr(value, "to"):
                    try:
                        moved[key] = value.to(device)
                    except Exception:
                        moved[key] = value
                else:
                    moved[key] = value
            return moved

        return inputs

    def is_loaded(self) -> bool:
        return self._model is not None and self._tokenizer is not None

    # ------------------------------ protocol -------------------------------

    def healthcheck(self) -> OrganHealth:
        return OrganHealth(
            name=self.name,
            status="ready" if self.is_loaded() else "uninitialized",
            model_id=self.model_id,
            capabilities=tuple(sorted(self.capabilities)),
            detail="loaded" if self.is_loaded() else "weights not loaded",
        )

    def generate(self, prompt: str, *, max_new_tokens: int = 128) -> str:
        self._load()

        if self._tokenizer is None or self._model is None:
            raise RuntimeError("Model/tokenizer failed to initialize")

        inputs = self._as_prompt_tokens(prompt)
        inputs = self._move_inputs_to_model_device(inputs)
        input_ids = inputs["input_ids"]
        prompt_len = self._shape_len(input_ids)

        import torch

        with torch.no_grad():
            generated = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=self._do_sample_default,
                pad_token_id=self._tokenizer.eos_token_id,
            )

        return self._decode(generated[0][prompt_len:])

    def chat(self, messages: list[dict[str, str]], *, max_new_tokens: int = 128) -> str:
        self._load()
        if self._tokenizer is None or self._model is None:
            raise RuntimeError("Model/tokenizer failed to initialize")

        if hasattr(self._tokenizer, "apply_chat_template"):
            payload = self._tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                return_tensors="pt",
                return_dict=True,
            )
        else:
            # Minimal fallback that keeps tests deterministic if a tokenizer
            # implementation does not expose apply_chat_template.
            user_text = "\n".join(
                f"{msg.get('role', 'user')}: {msg.get('content', '')}" for msg in messages
            )
            payload = self._as_prompt_tokens(user_text)

        payload = self._move_inputs_to_model_device(payload)
        input_ids = payload["input_ids"]
        prompt_len = self._shape_len(input_ids)

        import torch

        with torch.no_grad():
            generated = self._model.generate(
                **payload,
                max_new_tokens=max_new_tokens,
                do_sample=self._do_sample_default,
                pad_token_id=self._tokenizer.eos_token_id,
            )

        return self._decode(generated[0][prompt_len:])
