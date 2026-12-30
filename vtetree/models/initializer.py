"""Load only the tools selected for this run."""

from importlib import import_module

TOOLS = (
    "Generalist_Solution_Generator_Tool",
    "Zoom_in_image_Tool",
    "Object_Detector_Tool",
    "Python_Code_Generator_Tool",
    "Segmentation_Tool",
    "Depth_Estimate_Tool",
)


def tool_class(name):
    if name not in TOOLS:
        raise ValueError(f"Unknown tool: {name}")
    module = import_module(f"vtetree.tools.{name.lower().removesuffix('_tool')}.tool")
    return getattr(module, name)


def metadata(tools):
    result = {}
    for name, tool in tools.items():
        result[name] = {
            key: getattr(tool, key)
            for key in (
                "tool_name",
                "tool_description",
                "tool_version",
                "input_types",
                "output_type",
                "demo_commands",
                "user_metadata",
            )
        }
        result[name]["require_llm_engine"] = getattr(
            type(tool), "require_llm_engine", False
        )
    return result
