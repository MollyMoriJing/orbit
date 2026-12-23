from __future__ import annotations

import json
from pathlib import Path

import pytest

from orbit.core.errors import TrajectoryConversionError
from orbit.run.protocol.episode_protocol import _exact_token_metrics

pytestmark = pytest.mark.unit


def test_exact_token_evidence_is_consumed_without_retokenization(tmp_path: Path) -> None:
    path = tmp_path / "logs/gateway/tokens/call-1.json"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            {
                "prompt_token_ids": [1, 2],
                "completion_token_ids": [3],
                "logprobs": [-0.1],
                "sampled_mask": [False, False, True],
                "temperature": 0.7,
            }
        )
    )

    metrics = _exact_token_metrics(tmp_path, "call-1")

    assert metrics is not None
    assert metrics.prompt_token_ids == [1, 2]
    assert metrics.completion_token_ids == [3]
    assert metrics.logprobs == [-0.1]
    assert metrics.extensions == {
        "org.agentslastexam.orbit": {
            "sampled_mask": [False, False, True],
            "temperature": 0.7,
        }
    }
    assert not path.exists()


def test_invalid_exact_token_evidence_is_retained_for_diagnosis(tmp_path: Path) -> None:
    path = tmp_path / "logs/gateway/tokens/call-1.json"
    path.parent.mkdir(parents=True)
    path.write_text('{"prompt_token_ids":"not-a-list"}')

    with pytest.raises(TrajectoryConversionError, match="invalid exact token evidence"):
        _exact_token_metrics(tmp_path, "call-1")

    assert path.is_file()


def test_round_and_final_share_exact_child_tokens_without_duplicate_links(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from atif.v2 import Action

    from orbit.core.trajectory import TrajectoryBuilder, agent_metadata
    from orbit.run.harnesses.claude_code import ClaudeCodeHarness
    from orbit.run.protocol.episode_protocol import EpisodeProtocol

    path = tmp_path / "logs/gateway/tokens/call-1.json"
    path.parent.mkdir(parents=True)
    path.write_text('{"prompt_token_ids":[1,2],"completion_token_ids":[3]}')
    (tmp_path / "trace.transport.jsonl").write_text(
        '{"kind":"call","provider_response_id":"r","call_id":"call-1"}\n'
    )
    agent = agent_metadata(name="test", version="1")
    root = TrajectoryBuilder(trajectory_id="root", agent=agent)
    root.add(source="user", content="work", event_ids=["r"])
    root.add(source="agent", actions=[Action(action_id="a", name="Task")])
    root.link_child("child", 2, "a")
    child = TrajectoryBuilder(trajectory_id="child", agent=agent)
    for text in ["first", "duplicate"]:
        child.add(source="agent", content=text, event_ids=["r"])
    document = root.build(children=[child.build()])
    ctx = SimpleNamespace(run_dir=tmp_path, secrets=())
    protocol = EpisodeProtocol(ClaudeCodeHarness())
    for consume in (False, True):
        linked, links = protocol._linked_trajectory(ctx, document, consume_tokens=consume)
        assert links == [("call-1", "child", 1)]
        first, duplicate = linked.trajectories[1].steps
        assert first.metrics.response_id == "r"
        assert first.metrics.prompt_token_ids == [1, 2]
        assert duplicate.metrics is None
        assert path.exists() is not consume
