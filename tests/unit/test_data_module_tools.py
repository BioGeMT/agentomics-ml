from agentomics.tools.data_module_tools import create_code_tools


def test_code_tools_write_only_inside_their_working_folder(initialized_data_module_config, tmp_path):
    working_dir = tmp_path / "working_folder"
    working_dir.mkdir()
    write_python_tool = {tool.name: tool for tool in create_code_tools(initialized_data_module_config, working_dir)}["write_python"]

    write_python_tool.function(code="x = 1\n", file_path=str(working_dir / "inside.py"))
    write_python_tool.function(code="x = 1\n", file_path=str(tmp_path / "outside.py"))

    assert (working_dir / "inside.py").read_text(encoding="utf-8") == "x = 1\n"
    assert not (tmp_path / "outside.py").exists()
