import time

from pydantic_ai import Tool
from pathlib import Path
from .bash_tool import BashProcess


def create_run_python_tool(working_dir: Path, scripts_dir: Path, environment_path: Path, agent_user: str, timeout: int):
    bash = BashProcess(
        working_dir=working_dir,
        timeout=timeout,
    )

    def _run_python(python_file_path: str, args: str = ""):
        """
        A tool used to run a python file with optional command line arguments.
        This tool can run long running python scripts.
        Returns the command line output of the run.
        When training a model, prefer using this tool over bash tool.

        Args:
            python_file_path: A full absolute path to the python file to run. Must be a path to an existing python file.
            args: Command line arguments to pass to the script. Use standard CLI format, e.g. "--epochs 10 --lr 0.001" or "" for no arguments.
        """
        start_time = time.time()
        # validate path is a file
        if not Path(python_file_path).is_file():
            return f"{python_file_path} is not a valid python file path"
        if not str(Path(python_file_path).resolve()).startswith(str(scripts_dir.resolve())):
            return f"{python_file_path} must be inside {scripts_dir}"

        if args and args.strip():
            command = f"conda run -p {environment_path} --no-capture-output python {python_file_path} {args.strip()}"
        else:
            command = f"conda run -p {environment_path} --no-capture-output python {python_file_path}"
        command = f"runuser -u {agent_user} -- {command}"
        out = bash.run(command)
        timer_msg = f"\n[Tool call took {time.time() - start_time:.1f} seconds]"
        return out + timer_msg
    
    run_python_tool = Tool(
        function=_run_python, 
        takes_ctx=False, 
        require_parameter_descriptions=True,
        name="run_python",
        sequential=True,
    )
    return run_python_tool
