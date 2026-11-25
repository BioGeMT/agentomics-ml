from agentomics.utils.ml_tasks.base import MLTask
from agentomics.utils.ml_tasks.classification import ClassificationTask
from agentomics.utils.ml_tasks.conditional_generation import ConditionalGenerationTask
from agentomics.utils.ml_tasks.regression import RegressionTask


_TASK_REGISTRY: dict[str, MLTask] = {
    task.name: task for task in (ClassificationTask(), RegressionTask(), ConditionalGenerationTask())
}


def get_tasks() -> tuple[MLTask, ...]:
    return tuple(_TASK_REGISTRY.values())

def get_task_names() -> tuple[str, ...]:
    return tuple(_TASK_REGISTRY)
def get_task(task_type: str) -> MLTask:
    try:
        return _TASK_REGISTRY[task_type]
    except KeyError:
        raise ValueError(
            f"Unknown task_type: {task_type}. Expected one of {tuple(_TASK_REGISTRY)}."
        ) from None

def get_task_to_metrics_names():
    return {task.name: list(task.metrics()) for task in get_tasks()}

def resolve_val_metric(task_type: str, val_metric: str | None = None, task_metadata: dict | None = None) -> str:
    task = get_task(task_type)
    default, metrics = (
        task.validation_metrics(task_metadata) if task_metadata is not None
        else (task.default_validation_metric(), task.metrics())
    )
    if not val_metric:
        return default

    allowed = list(metrics)
    if val_metric not in allowed:
        raise ValueError(
            f"Validation metric '{val_metric}' is invalid for task type '{task_type}'. "
            f"Allowed metrics: {', '.join(allowed)}"
        )
    return val_metric
