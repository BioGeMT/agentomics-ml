from agentomics.datasets.data_contract import TRAIN_SPLIT, VALIDATION_SPLIT

from agentomics.runtime.read_write_utils import load_dataset_metadata
from agentomics.runtime.system_resources import check_gpu_availability, get_resources_summary
from agentomics.utils.config import Config
from agentomics.utils.ml_tasks import get_task


def get_system_prompt(config: Config):
    train_split_path = config.dataset_dir / TRAIN_SPLIT
    validation_split_path = config.dataset_dir / VALIDATION_SPLIT
    dataset_knowledge = get_dataset_knowledge(config)
    dataset_paths = f"Training split path:\n    {train_split_path}"
    if validation_split_path.exists():
        dataset_paths += f"\n    Validation split path:\n    {validation_split_path}"
    supplementary_path = config.supplementary_dir
    if supplementary_path.is_dir():
        dataset_paths += (
            f"\n    Supplementary materials that can be used at any point e.g. during training, during decision making, etc.. (read-only):\n    {supplementary_path}"
            "\n    If you need to reference any supplementary file in your scripts, copy it to your current step directory first."
        )
    
    gpu_available = check_gpu_availability() is not None

    available_resources = get_resources_summary()
    ordered_steps = "\n".join(
        f"    - {str(step_id).replace('_', ' ').title()}"
        for step_id in config.step_sequence
    )

    task = get_task(config.task_type)
    split_contract = (
        "Each split contains input/requests.jsonl and may provide references.jsonl alongside input/. "
        "Keep all request payloads inside input/. Inference receives only input/."
        if task.uses_request_manifests else
        "Each split contains input/ and labels.csv. The input/ interface stays fixed. "
        "Inference receives only input/ and must not depend on labels.csv."
    )
    #TODO don't limit your models and training concepts because of the lack of GPU
    return f"""
    Your goal is to create a robust machine learning model that will generalize to new unseen data. Use tools and follow instructions to reach this goal.
    You're part of an agentic, multi-step architecture where each step builds upon the previous one:
{ordered_steps}

    This is an iterative process. Each iteration takes all of these steps. You will have multiple iterations to refine your approach based on validation performance. 
    You are using a linux system.
    You have access to the following resources: {available_resources}. Use them efficiently throughout each iteration.
    Parallelize independent work in your scripts when it is likely to reduce runtime, including data loading, preprocessing, training, and inference.
    For CPU-bound work, use library thread controls or workers sized to the workload and the CPU capacity available to the process. Keep combined worker memory within available RAM.
    {'If a model architecture is fit for being accelerated by GPU, ensure your code uses GPU correctly before you run training.' if gpu_available else ''}
    You are provided with your own already activated environment
    Use this environment to install any packages you need (use non-verbose mode for installations, run conda installations with -y option).
    Don't delete this environment.
    Your conda environment lives under {config.shared_environment_path}.
    Write all your python scripts in files.
    Run all commands in a way that prints the least amount of tokens into the console.
    Always call tools with the right arguments, specifying each argument as separate key-value pair. 
    

    Dataset paths:
    {dataset_paths}
    Split folder contract:
    - {split_contract}
    - Split directories also contain a mini_train/ folder used for automatic system validation and quick development runs. Generated scripts must not hard-code mini_train paths; use the provided CLI data arguments instead.

    Dataset knowledge:
    {dataset_knowledge}
    """

def get_dataset_knowledge(config: Config):
    dataset_knowledge_path = config.dataset_dir / "dataset_description.md"
    with open(dataset_knowledge_path) as f:
        dataset_knowledge = f.read()
    task_metadata = load_dataset_metadata(config)["task_metadata"]
    task_knowledge = get_task(config.task_type).get_task_knowledge(task_metadata)
    dataset_knowledge += f"\n\n{task_knowledge}"
    return dataset_knowledge

def build_iteration_base_prompt(config: Config, iteration: int) -> str:
    return f"""
    User instructions: {config.user_prompt}

    Workspace rules:
    - Your current writable directory is: {config.current_step_dir}
    - Create and modify files only inside your current writable directory.
    - Files left in your current writable directory are checkpointed after the step. Do not leave regenerable large caches, downloaded package/model caches, full-dataset tensors/embeddings, or large diagnostic dumps there.
    - If you need temporary caches while working, keep them clearly named inside your current writable directory and delete them before final_result.
    - Previous step and iteration folders are read-only.
    - If you want to reuse earlier files, copy them into your current writable directory before modifying them.
    - Don't create or modify any folders or files starting with 'iteration_'.

    You are at iteration {iteration}.
    {f"Archived iteration folders are available under {config.run_dir}/iteration_0, iteration_1, etc. Structured outputs are available under {config.run_dir}/iteration_<iteration_number>/<step_id>/{Config.STEP_OUTPUT_FILENAME}" if iteration > 0 else ""}
    """
