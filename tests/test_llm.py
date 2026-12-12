"""ClaudeClient caching against a stub transport (offline): complete responses are cached,
refused or cut-off ones raise and are not."""

from types import SimpleNamespace

import pytest

from cbm_eval.stages.discovery import LLMDiscovery
from cbm_eval.stages.llm import ClaudeClient


class StubTransport:
    def __init__(self, stop_reason="end_turn", text="- feathers\n- beak"):
        self.calls, self.stop_reason, self.text = [], stop_reason, text
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self.create))

    def create(self, **kw):
        self.calls.append(kw)
        return SimpleNamespace(
            stop_reason=self.stop_reason,
            stop_details=None,
            content=[SimpleNamespace(type="text", text=self.text)],
        )


def test_complete_responses_are_cached(tmp_path):
    stub = StubTransport()
    client = ClaudeClient(cache_dir=tmp_path, client=stub)
    assert client.complete("list bird parts") == stub.text
    assert client.complete("list bird parts") == stub.text
    assert len(stub.calls) == 1


@pytest.mark.parametrize(
    "stop_reason, match", [("max_tokens", "raise `max_tokens`"), ("refusal", "refused")]
)
def test_cut_off_or_refused_responses_raise_and_are_not_cached(
    tmp_path, stop_reason, match
):
    stub = StubTransport(stop_reason=stop_reason, text="- feathers\n- be")
    client = ClaudeClient(max_tokens=16, cache_dir=tmp_path, client=stub)
    with pytest.raises(RuntimeError, match=match):
        client.complete("list bird parts")
    assert not list(tmp_path.glob("*.json"))


def test_discovery_passes_max_tokens(tmp_path, monkeypatch):
    from cbm_eval.stages import discovery

    stub = StubTransport()
    monkeypatch.setattr(
        discovery, "ClaudeClient", lambda **kw: ClaudeClient(client=stub, **kw)
    )
    ctx = SimpleNamespace(cache_dir=tmp_path, class_names=["sparrow"])
    LLMDiscovery(prompts=["features"], max_tokens=123).discover(ctx)
    assert stub.calls[0]["max_tokens"] == 123


def test_replacing_image_at_same_path_misses_cache(tmp_path):
    stub = StubTransport()
    client = ClaudeClient(cache_dir=tmp_path / "cache", client=stub)
    image = tmp_path / "bird.jpg"
    image.write_bytes(b"first")
    client.complete("describe", [str(image)])
    image.write_bytes(b"second")
    stub.text = "different bird"
    assert client.complete("describe", [str(image)]) == "different bird"
    assert len(stub.calls) == 2


def test_moving_image_reuses_cached_response(tmp_path):
    stub = StubTransport()
    client = ClaudeClient(cache_dir=tmp_path / "cache", client=stub)
    image = tmp_path / "bird.jpg"
    image.write_bytes(b"same image")
    client.complete("describe", [str(image)])
    moved = image.rename(tmp_path / "renamed.jpg")
    assert client.complete("describe", [str(moved)]) == stub.text
    assert len(stub.calls) == 1


def test_image_key_preserves_order_and_media_type(tmp_path):
    client = ClaudeClient(client=StubTransport())
    first, second = tmp_path / "a.jpg", tmp_path / "b.jpg"
    first.write_bytes(b"first")
    second.write_bytes(b"second")
    paths = [str(first), str(second)]
    key = client.cache_key("describe", paths)
    assert key != client.cache_key("describe", paths[::-1])
    png = first.rename(tmp_path / "a.png")
    assert key != client.cache_key("describe", [str(png), str(second)])
    assert client.cache_key("describe")["images"] == []
