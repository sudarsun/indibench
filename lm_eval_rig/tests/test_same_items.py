"""Our translation tasks render the same items with the same prompts every time (uses the real lm-eval).

This is the "same inputs for every model" property, checked at the source: the prompt lm-eval builds for an
item depends only on the task file, the data and the few-shot seed — never on which model is being tested.
Also checks demonstrations come from FLORES dev and never include the test sentence itself.
"""
from pathlib import Path

import pytest

from rig.common import custom_task_index, render_tasks
from tests.conftest import write_translation_data

lm_eval = pytest.importorskip("lm_eval")
from lm_eval.tasks import TaskManager, get_task_dict  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TASKS = sorted(custom_task_index(ROOT / "tasks"))


def prompts(include: Path, task: str, seed: int = 1234) -> list[str]:
    t = get_task_dict([task], TaskManager(include_path=str(include)))[task]
    t.set_fewshot_seed(seed=seed)
    return [t.fewshot_context(doc, num_fewshot=5) for doc in t.test_docs()]


@pytest.fixture(scope="module")
def rendered(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("same_items")
    write_translation_data(tmp / "data")
    render_tasks(tmp / "tasks", data_dir=tmp / "data", tasks_dir=ROOT / "tasks")
    return tmp / "tasks"


@pytest.mark.parametrize("task", TASKS)
def test_prompts_are_deterministic(rendered, task):
    first, second = prompts(rendered, task), prompts(rendered, task)
    assert first == second and len(first) == 6


@pytest.mark.parametrize("task", TASKS)
def test_five_demonstrations_from_dev_never_the_test_item(rendered, task):
    t = get_task_dict([task], TaskManager(include_path=str(rendered)))[task]
    t.set_fewshot_seed(seed=1234)
    src = "eng_Latn" if task.endswith("_en_ta") else "tam_Taml"
    for doc in t.test_docs():
        ctx = t.fewshot_context(doc, num_fewshot=5)
        assert ctx.count("sentence:") == 12                # 5 demos x 2 lines + the test item's 2 lines
        assert ctx.count("flores_dev ") == 10              # all 5 demos (source + target) come from FLORES dev
        assert ctx.count(doc[src]) == 1                    # the test sentence appears once: as the question
        assert ctx.endswith(doc[src] + "\n" + ("Tamil" if src == "eng_Latn" else "English") + " sentence:")
