"""Unit tests for HASE sandbox isolation and unified action space (§3.2)."""

from hase.sandbox import WorkspaceSandbox, parse_action
from hase.types import HarnessState


def test_parse_xml_and_json_actions() -> None:
    act = parse_action("<think>Checking files first</think>\n<ls/>")
    assert act.kind == "ls"
    assert act.is_read_op

    cat_act = parse_action('<cat path="validator.py"/>')
    assert cat_act.kind == "cat"
    assert cat_act.args["path"] == "validator.py"

    ow_act = parse_action('<overwrite path="prompt.txt">\nNew strategy\n</overwrite>')
    assert ow_act.kind == "overwrite"
    assert ow_act.args == {"path": "prompt.txt", "content": "New strategy"}
    assert ow_act.is_edit_op

    rep_act = parse_action(
        '<replace path="prompt.txt"><old>old_str</old><new>new_str</new></replace>'
    )
    assert rep_act.kind == "replace"
    assert rep_act.args == {"path": "prompt.txt", "old": "old_str", "new": "new_str"}

    cls_act = parse_action("<classification>Dengue</classification>")
    assert cls_act.kind == "submit"
    assert cls_act.args["content"] == "Dengue"

    json_act = parse_action('```json\n{"action": "grep", "pattern": "return", "path": "a.py"}\n```')
    assert json_act.kind == "grep"
    assert json_act.args["pattern"] == "return"


def test_rollout_local_isolation_and_whitelist_permissions() -> None:
    persistent = HarnessState(
        files={
            "prompt.txt": "Initial prompt",
            "validator.py": "def validate(x):\n    return True\n",
            "task_spec.txt": "Immutable spec",
        },
        guidance_files={"prompt.txt"},
        eval_files={"validator.py"},
        readonly_files={"task_spec.txt"},
    )
    sandbox = WorkspaceSandbox(persistent)

    # Readonly file cannot be overwritten
    err_msg = sandbox.execute(
        parse_action('<overwrite path="task_spec.txt">hacked</overwrite>')
    )
    assert "PermissionError" in err_msg
    assert sandbox.harness.files["task_spec.txt"] == "Immutable spec"

    # Syntax errors in Python harness edits are caught without corrupting file
    syn_msg = sandbox.execute(
        parse_action('<overwrite path="validator.py">def broken(:\n</overwrite>')
    )
    assert "SyntaxError" in syn_msg
    assert "def validate(x):" in sandbox.harness.files["validator.py"]

    # Valid rollout-local edit mutates sandbox copy, NOT persistent harness
    ok_msg = sandbox.execute(
        parse_action('<overwrite path="prompt.txt">Updated rollout prompt</overwrite>')
    )
    assert "Updated 'prompt.txt'" in ok_msg
    assert sandbox.harness.files["prompt.txt"] == "Updated rollout prompt"
    assert persistent.files["prompt.txt"] == "Initial prompt"
