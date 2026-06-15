"""Tests for the new neural organ layer."""

from __future__ import annotations

from dataclasses import dataclass

from brain.organs.base import NeuralOrgan
from brain.organs.hf_text_organ import HuggingFaceTextOrgan
from brain.organs.registry import OrganRegistry
from brain.organs.smollm2_organ import SmolLM2Organ


class _MockTokenizer:
    eos_token_id = 0

    def __call__(self, prompt: str, *, return_tensors: str, add_special_tokens: bool = True):
        return {"input_ids": [[1, 2, 3]]}

    def apply_chat_template(
        self, messages, *, add_generation_prompt: bool, return_tensors: str, return_dict: bool
    ):
        return {"input_ids": [[4, 5, 6]]}

    def decode(self, tokens, skip_special_tokens: bool = True) -> str:
        return f"decoded({len(tokens)})"


class _MockModel:
    def generate(self, **kwargs):
        input_ids = kwargs["input_ids"]
        prompt_len = len(input_ids[0])
        if "chat" in kwargs.get("messages_signature", ""):
            return [[10, 11, 12, 13][prompt_len:]]
        return [[20, 21, 22, 23][prompt_len:]]

    def eval(self):
        return None


@dataclass
class _DummyOrgan:
    name: str = "dummy"
    model_id: str = "dummy"
    capabilities: set[str] = None

    def __post_init__(self):
        if self.capabilities is None:
            self.capabilities = {"chat", "generate"}

    def healthcheck(self):
        return None

    def generate(self, prompt: str, *, max_new_tokens: int = 128) -> str:
        return "generated"

    def chat(self, messages: list[dict[str, str]], *, max_new_tokens: int = 128) -> str:
        return "chatted"


class _TestableHFOrgan(HuggingFaceTextOrgan):
    def _load(self):
        self._tokenizer = _MockTokenizer()
        self._model = _MockModel()


class _MoveAwareTensor:
    def __init__(self) -> None:
        self.to_calls: list[object] = []

    @property
    def shape(self) -> tuple[int, int]:
        return (1, 3)

    def to(self, device):
        self.to_calls.append(device)
        return self


def test_registry_register_and_get():
    registry = OrganRegistry()
    organ = _DummyOrgan()
    registry.register(organ)

    got = registry.get("dummy")
    assert got is organ
    assert registry.default() is organ
    assert registry.list() == [organ]


def test_smollm2_metadata():
    organ = SmolLM2Organ()
    assert organ.model_id == "HuggingFaceTB/SmolLM2-360M-Instruct"
    assert organ.name == "smollm2"
    assert "chat" in organ.capabilities
    assert "generate" in organ.capabilities


def test_hf_organ_lazy_load_and_healthcheck():
    organ = HuggingFaceTextOrgan("HuggingFaceTB/SmolLM2-360M-Instruct")
    assert not organ.is_loaded()
    health = organ.healthcheck()
    assert health.status == "uninitialized"
    assert health.model_id == "HuggingFaceTB/SmolLM2-360M-Instruct"


def test_hf_organ_mock_subclass_generate_chat():
    organ = _TestableHFOrgan("test-override")
    assert not organ.is_loaded()
    assert organ.generate("prompt") == "decoded(0)"
    assert organ.chat([{"role": "user", "content": "hi"}]) == "decoded(0)"


def test_hf_organ_moves_inputs_to_model_device():
    organ = _TestableHFOrgan("test-override")
    token = _MoveAwareTensor()
    moved = organ._move_inputs_to_model_device({"input_ids": token, "attention_mask": [1, 2, 3]})
    assert moved["attention_mask"] == [1, 2, 3]
    assert token.to_calls == []

    organ._model = type("_MockModel", (), {"device": "cpu"})()
    moved = organ._move_inputs_to_model_device({"input_ids": token, "attention_mask": token})
    assert token.to_calls == ["cpu", "cpu"]


def test_hf_organ_handles_missing_model_device():
    organ = _TestableHFOrgan("test-override")
    token = _MoveAwareTensor()
    organ._model = type("_MockModel", (), {})()
    moved = organ._move_inputs_to_model_device({"input_ids": token})
    assert moved["input_ids"] is token
    assert token.to_calls == []
