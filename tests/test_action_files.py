"""Static checks on action.yml and the workflow that dogfoods it."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def load(path):
    return yaml.safe_load((ROOT / path).read_text())


def test_action_is_composite_with_expected_inputs():
    action = load("action.yml")
    assert action["runs"]["using"] == "composite"
    inputs = action["inputs"]
    assert inputs["groq_api_key"]["required"] is True
    assert inputs["github_token"]["default"] == "${{ github.token }}"
    assert {"max_files", "fail_on", "max_comments", "model", "post"} <= set(inputs)
    steps = action["runs"]["steps"]
    assert steps[0]["uses"] == "actions/setup-python@v5"
    assert steps[0]["with"]["python-version"] == "3.11"
    assert "--post" in steps[-1]["run"]


def test_action_never_interpolates_inputs_into_scripts():
    for step in load("action.yml")["runs"]["steps"]:
        assert "${{" not in step.get("run", ""), step.get("name")


def test_workflow_uses_pull_request_not_target():
    wf = load(".github/workflows/autoreview.yml")
    triggers = wf[True] if True in wf else wf["on"]  # PyYAML reads the key `on` as True
    assert set(triggers) == {"pull_request"}
    assert triggers["pull_request"]["types"] == ["opened", "synchronize", "reopened"]
    code_lines = [ln for ln in (ROOT / ".github/workflows/autoreview.yml").read_text().splitlines()
                  if not ln.lstrip().startswith("#")]
    assert not any("pull_request_target" in ln for ln in code_lines)
    assert wf["permissions"] == {"contents": "read", "pull-requests": "write"}
    steps = wf["jobs"]["review"]["steps"]
    review_step = next(s for s in steps if s.get("uses") == "./")
    assert review_step["if"] == "steps.gate.outputs.enabled == 'true'"
