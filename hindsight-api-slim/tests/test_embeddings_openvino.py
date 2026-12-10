"""Tests for the OpenVINO embeddings provider."""

import os

import numpy as np
import pytest

from hindsight_api.config import clear_config_cache
from hindsight_api.engine.embeddings import OpenVINOEmbeddings, create_embeddings_from_env


@pytest.fixture
def _fresh_config():
    """``create_embeddings_from_env`` reads the cached config; keep env-driven tests isolated."""
    clear_config_cache()
    yield
    clear_config_cache()


class FakeTokenizer:
    pad_token_id = 0

    def __init__(self):
        self.calls = []

    def __call__(self, text, truncation, max_length, return_tensors):
        length = min(len(text), max_length)
        self.calls.append({"text": text, "length": length, "truncation": truncation, "max_length": max_length})
        ids = np.arange(1, length + 1, dtype=np.int64).reshape(1, length)
        return {"input_ids": ids, "attention_mask": np.ones((1, length), dtype=np.int64)}


class FakeCompiled:
    """CLS slot gets [0, 1], later slots [1, 0], the last (pad) slot [9, 9]."""

    def __init__(self):
        self.calls = []

    def output(self, index):
        assert index == 0
        return 0

    def __call__(self, inputs):
        ids = np.asarray(inputs["input_ids"])
        mask = np.asarray(inputs["attention_mask"])
        length = ids.shape[1]
        self.calls.append({"shape": ids.shape, "last_id": int(ids[0, -1]), "mask": mask[0].tolist()})
        hidden = np.zeros((1, length, 2), dtype=np.float32)
        hidden[0, 0] = [0.0, 1.0]
        hidden[0, 1:] = [1.0, 0.0]
        hidden[0, -1] = [9.0, 9.0]
        return {0: hidden}


class FakePooledCompiled:
    """An IR exported with CLS pooling and normalization already baked in."""

    def output(self, index):
        assert index == 0
        return 0

    def __call__(self, inputs):
        return {0: np.array([[3.0, 4.0]], dtype=np.float32)}


def _make(pooling="cls", normalize=True, buckets="4,8", max_tokens=8, compiled=None):
    embeddings = OpenVINOEmbeddings(
        model_path="model.xml",
        buckets=buckets,
        max_tokens=max_tokens,
        pooling=pooling,
        normalize=normalize,
    )
    embeddings._tokenizer = FakeTokenizer()
    embeddings._compiled = {bucket: (compiled or FakeCompiled()) for bucket in embeddings.buckets}
    embeddings._dimension = 2
    return embeddings, embeddings._compiled[embeddings.buckets[0]]


async def test_openvino_cls_pooling_pads_to_bucket_and_normalizes():
    embeddings, compiled = _make()

    vectors = await embeddings.encode(["abc"])

    assert compiled.calls == [{"shape": (1, 4), "last_id": 0, "mask": [1, 1, 1, 0]}]
    assert vectors[0] == pytest.approx([0.0, 1.0])


async def test_openvino_mean_pooling_ignores_padded_positions():
    embeddings, _ = _make(pooling="mean")

    vectors = await embeddings.encode(["abc"])

    # [0, 1] + [1, 0] + [1, 0] over three real tokens, normalized; the pad slot [9, 9] is masked out.
    assert vectors[0] == pytest.approx([0.894427, 0.447214], rel=1e-5)


async def test_openvino_normalize_false_returns_raw_pooled_vector():
    embeddings, _ = _make(normalize=False)

    vectors = await embeddings.encode(["abc"])

    assert vectors[0] == pytest.approx([0.0, 1.0])


async def test_openvino_pre_pooled_2d_output_passes_through():
    embeddings, _ = _make(compiled=FakePooledCompiled())

    vectors = await embeddings.encode(["abc"])

    assert vectors[0] == pytest.approx([0.6, 0.8])


async def test_openvino_encode_requires_initialize():
    embeddings = OpenVINOEmbeddings(model_path="model.xml")

    with pytest.raises(RuntimeError, match="Call initialize"):
        await embeddings.encode(["abc"])


def test_openvino_requires_model_path():
    with pytest.raises(ValueError, match="OPENVINO_MODEL_PATH"):
        OpenVINOEmbeddings(model_path="")


def test_openvino_rejects_unknown_device():
    with pytest.raises(ValueError, match="NPU, CPU or GPU"):
        OpenVINOEmbeddings(model_path="model.xml", device="XPU")


def test_openvino_rejects_invalid_pooling():
    with pytest.raises(ValueError, match="mean.*cls|cls.*mean"):
        OpenVINOEmbeddings(model_path="model.xml", pooling="max")


def test_openvino_buckets_are_sorted_deduped_and_capped():
    embeddings = OpenVINOEmbeddings(model_path="model.xml", max_tokens=16, buckets="8,4,8,999,0")

    assert embeddings.buckets == [4, 8, 16]


def test_openvino_buckets_fall_back_to_max_tokens():
    embeddings = OpenVINOEmbeddings(model_path="model.xml", max_tokens=32, buckets="999")

    assert embeddings.buckets == [32]


def test_openvino_tokenizer_defaults_to_model_directory():
    embeddings = OpenVINOEmbeddings(model_path=os.path.join("models", "bge", "model.xml"))

    assert embeddings.tokenizer_name_or_path == os.path.join("models", "bge")
    assert embeddings.model_name == "bge"


def test_create_embeddings_from_env_supports_openvino_provider(monkeypatch, _fresh_config):
    monkeypatch.setenv("HINDSIGHT_API_EMBEDDINGS_PROVIDER", "openvino")
    monkeypatch.setenv("HINDSIGHT_API_EMBEDDINGS_OPENVINO_MODEL_PATH", "C:/models/bge/model.xml")
    monkeypatch.setenv("HINDSIGHT_API_EMBEDDINGS_OPENVINO_DEVICE", "cpu")
    monkeypatch.setenv("HINDSIGHT_API_EMBEDDINGS_OPENVINO_BUCKETS", "128,512")

    embeddings = create_embeddings_from_env()

    assert isinstance(embeddings, OpenVINOEmbeddings)
    assert embeddings.provider_name == "openvino"
    assert embeddings.device == "CPU"
    assert embeddings.buckets == [128, 512]


def test_create_embeddings_from_env_openvino_requires_model_path(monkeypatch, _fresh_config):
    monkeypatch.setenv("HINDSIGHT_API_EMBEDDINGS_PROVIDER", "openvino")
    monkeypatch.delenv("HINDSIGHT_API_EMBEDDINGS_OPENVINO_MODEL_PATH", raising=False)

    with pytest.raises(ValueError, match="OPENVINO_MODEL_PATH"):
        create_embeddings_from_env()


@pytest.mark.skipif(
    not os.environ.get("HINDSIGHT_TEST_OPENVINO_IR"),
    reason="set HINDSIGHT_TEST_OPENVINO_IR to a model.xml to run the NPU integration test",
)
async def test_openvino_initialize_and_encode_on_real_ir():
    embeddings = OpenVINOEmbeddings(
        model_path=os.environ["HINDSIGHT_TEST_OPENVINO_IR"],
        device=os.environ.get("HINDSIGHT_TEST_OPENVINO_DEVICE", "NPU"),
    )

    await embeddings.initialize()
    vectors = await embeddings.encode(["hello"])

    assert len(vectors) == 1
    assert len(vectors[0]) == embeddings.dimension
