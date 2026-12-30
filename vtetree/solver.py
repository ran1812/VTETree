import ast
import decimal
import json
import os
import re
import time

import numpy as np
import sympy

from vtetree.models.global_tokens import reset_tokens, summary

plan_pattern = r"Step\s+(\d+):\s*(.*?)\s*\n\[?\s*Input\s*image\s*:\s*(.*?)\s*\]?\s*\nAction:\s*(.*?)\n"


def _canonicalize_input_image(s: str) -> str:
    if not s:
        return "original image"
    s = s.strip()
    if s.lower() == "original image":
        return "original image"
    # Expect formats like: generated image from Plan 2 Step 1
    m = re.search(r"generated\s+image\s+from\s+(.*)$", s, re.I)
    if m:
        ref = m.group(1).strip()
        # Normalize spacing/case for labels like "Plan 2 Step 1"
        # Accept also forms like "Step 1" (we will resolve against current plan if needed in caller)
        ref = re.sub(r"\s+", " ", ref)
        return f"generated image from {ref}"
    return s


def extract_pairs(plan_list_with_step, avaliable_tools):
    """
    Parse plans into a flat list of step dicts with dependencies.

    Returns: List[Dict] with keys: plan, step, sub_goal, tool_name, input_image_raw, input_image
    """
    enriched_steps = []
    for plan_idx, sublist in enumerate(plan_list_with_step, start=1):
        for item in sublist:
            item = (item or "") + "\n"
            match = re.search(plan_pattern, item, re.S | re.I)
            if match:
                step_no = int(match.group(1))
                sub_goal = match.group(2).strip()
                input_image_raw = match.group(3).strip()
                tool_name = match.group(4).strip()
                if tool_name not in avaliable_tools:
                    for tmp in avaliable_tools:
                        if tmp in tool_name:
                            tool_name = tmp
                            break
                if tool_name not in avaliable_tools:
                    tool_name = "Generalist_Solution_Generator_Tool"
                    input_image_raw = "original image"

                input_image = _canonicalize_input_image(input_image_raw)
                enriched_steps.append(
                    {
                        "plan": plan_idx,
                        "step": step_no,
                        "sub_goal": sub_goal,
                        "tool_name": tool_name,
                        "input_image_raw": input_image_raw,
                        "input_image": input_image,
                        # Helpful to have a canonical label for referencing
                        "label": f"Plan {plan_idx} Step {step_no}",
                    }
                )
    # Sort by (plan, step) to ensure parents are seen first in most cases
    enriched_steps.sort(key=lambda x: (x["plan"], x["step"]))
    return enriched_steps


def safe_json_dumps(obj):
    """通用的JSON序列化函数，可安全处理numpy类型等"""

    def convert(o):
        if isinstance(o, np.generic):  # 处理 np.int64, np.float32 等
            return o.item()
        elif isinstance(o, np.ndarray):  # 处理 np.array
            return o.tolist()
        elif isinstance(o, sympy.Basic):
            try:
                return float(o)
            except Exception:
                return str(o)
        # decimal 类型
        elif isinstance(o, decimal.Decimal):
            return float(o)
        elif isinstance(o, bytes):  # 处理 bytes
            return o.decode("utf-8", errors="ignore")
        elif isinstance(o, (set, tuple)):  # 处理 set/tuple
            return list(o)
        elif isinstance(o, dict):
            return {k: convert(v) for k, v in o.items()}
        elif isinstance(o, list):
            return [convert(v) for v in o]
        else:
            return o

    return json.dumps(convert(obj), ensure_ascii=False, indent=2)


class Solver:
    def __init__(
        self,
        planner,
        memory,
        executor,
        data_file: str,
        output_types: str = "direct",
        max_steps: int = 10,
        max_tokens: int = 4000,
        output_json_dir: str = "results",
        root_cache_dir: str = "cache",
        parallel_context_verification: bool = False,
        verification_max_workers: int = 8,
    ):
        self.planner = planner
        self.memory = memory
        self.executor = executor
        self.data_file = data_file
        self.max_steps = max_steps
        self.max_tokens = max_tokens
        self.output_json_dir = output_json_dir
        self.root_cache_dir = root_cache_dir
        self.parallel_context_verification = parallel_context_verification
        self.verification_max_workers = verification_max_workers

        self.output_types = output_types.lower().split(",")
        assert all(
            output_type in ["base", "final", "direct"]
            for output_type in self.output_types
        ), "Invalid output type. Supported types are 'base', 'final', 'direct'."

        self.benchmark_data = self.load_benchmark_data()

    def load_benchmark_data(self):
        from .data import load_examples

        return load_examples(self.data_file)

    def solve(self, indices=None):
        for index in range(len(self.benchmark_data)) if indices is None else indices:
            print(f"Running {self.benchmark_data[index]['sample_id']}")
            reset_tokens()
            self.memory.clean_memory()
            self.executor.reset()
            self.solve_single_problem(index)

    def solve_single_problem(self, index: int):
        """
        Solve a single problem from the benchmark dataset.

        Args:
            index (int): Index of the problem to solve
        """
        # Update cache directory for the executor
        _cache_dir = os.path.join(self.root_cache_dir, f"{index}/")
        self.planner.root_cache_dir = _cache_dir
        self.executor.set_query_cache_dir(_cache_dir)

        # Create output directory and file path
        json_dir = os.path.join(self.output_json_dir)

        os.makedirs(json_dir, exist_ok=True)

        output_file = os.path.join(json_dir, f"output_{index}.json")
        planner, memory = self.planner, self.memory
        problem = self.benchmark_data[index]
        question = problem["query"]
        image_path = problem["images"]
        answer = (
            problem.get("answer", "")
            + " in options: "
            + question.split("Options:")[-1].strip()
        )
        input_code = f"question = {repr(question)}\nimage_path = {repr(image_path)}\n"
        self.executor.run(input_code)

        # Initialize json_data with basic problem information
        json_data = {
            "sample_id": problem["sample_id"],
            "query": question,
            "image": image_path,
            "answer": answer,
        }

        if "metadata" in problem:
            json_data["metadata"] = problem["metadata"]

        # Generate base response if requested
        if "base" in self.output_types:
            base_response = self.planner.generate_base_response(
                question, image_path, self.max_tokens
            )
            json_data["base_response"] = base_response

        # If only base response is needed, save and return
        if set(self.output_types) == {"base"}:
            with open(output_file, "w") as f:
                json.dump(json_data, f, indent=4)
            return

        # Continue with query analysis and tool execution if final or direct responses are needed
        if {"final", "direct"} & set(self.output_types):
            plan_next_step_or_answer = None
            original_plan = self.planner.generate_plan_tree(question, image_path)

            json_data["original_plan"] = original_plan

            start_time = time.time()
            step_count = 0

            plan_list = [s.strip() for s in original_plan.split("====") if s.strip()]
            plan_list_with_step = []
            for item in plan_list:
                parts = [p.strip() for p in item.split("----") if p.strip()]
                # Ensure we pass only the text starting at the first 'Step'
                plan_list_with_step.append(
                    [
                        part[part.find("Step") :].strip() if "Step" in part else part
                        for part in parts
                    ]
                )
            parsed_steps = extract_pairs(plan_list_with_step, planner.available_tools)

            if not parsed_steps:
                raise ValueError("No valid plan steps in model response")
            # Build dependency-aware tree with dedup by (tool_name, input_image)
            memory.add_trace(parsed_steps)

            candidate_steps = ""

            if not memory.base_node.next:
                raise ValueError("The plan has no executable root step")
            for k, i in enumerate(memory.base_node.next):
                candidate_steps += (
                    f"Step {k + 1}: Tool name: {i.tool_name}; Sub_goal: {i.sub_goal}\n"
                )

            if "qwen" not in self.planner.llm_engine_name:
                steps = self.planner.select_step(
                    question, image_path, candidate_steps, len(memory.base_node.next)
                )

            else:
                steps = [1]

            start_node = memory.base_node.next[steps[0] - 1]
            sub_goal = start_node.sub_goal
            tool_name = start_node.tool_name

            if tool_name == "Generalist_Solution_Generator_Tool":
                sub_goal = sub_goal.split(".")[0]

            current_node = start_node

            stop_signature = False
            relevant_index = []
            name_list = []
            executed_step = 0
            while not stop_signature:
                executed_step += 1
                current_node.explore = True
                action_outputs = []
                path_images = []
                if name_list != []:
                    self.executor.reset_variables(name_list)
                    name_list = []
                if relevant_index != []:
                    for i in memory.all_list:
                        if i.index in relevant_index:
                            action_outputs.append(
                                f"Node {i.index}, {i.sub_goal} using {i.tool_name} has been executed, the output is {i.action}"
                            )
                            for aidx, action in enumerate(i.action):
                                result = action["result"]
                                if isinstance(result, dict) and result.get(
                                    "saved_image_path"
                                ):
                                    path_images.append(
                                        (result["saved_image_path"], i.tool_name)
                                    )
                                elif isinstance(result, list):
                                    for ridx, item in enumerate(result):
                                        if isinstance(item, dict) and item.get(
                                            "saved_image_path"
                                        ):
                                            path_images.append(
                                                (item["saved_image_path"], i.tool_name)
                                            )
                if len(action_outputs) > 0:
                    memory_text = os.linesep.join(action_outputs)
                else:
                    memory_text = ""

                code_blocks, name_list = self.planner.generate_candidate_command_more(
                    question,
                    image_path,
                    sub_goal,
                    tool_name,
                    path_images,
                    memory_text,
                    step_count,
                    self.max_steps,
                    _cache_dir,
                )
                current_node.code = code_blocks
                final_name_list = []
                results = []
                err = self.executor.try_run("\n".join(code_blocks))
                if err:
                    print("Tool command failed:", type(err).__name__)
                else:
                    for param_idx, i in enumerate(name_list):
                        if i in self.executor.globals:
                            result = self.executor.globals[i]
                            results.append(result)
                            final_name_list.append(i)
                name_list = final_name_list

                if executed_step >= self.max_steps + 1:
                    direct_output = self.planner.direct_generate_output(
                        question,
                        image_path,
                        path_images,
                        memory_text,
                    )
                    break
                if (
                    "object_detector" in tool_name.lower()
                    or "zoom" in tool_name.lower()
                    or "python" in tool_name.lower()
                    or "segment" in tool_name.lower()
                ):
                    if all(
                        lst is None or (isinstance(lst, list) and len(lst) == 0)
                        for lst in results
                    ):
                        current_action = []
                    else:
                        current_action = self.planner.verificate_context_single(
                            question,
                            image_path,
                            name_list,
                            self.executor.globals,
                            sub_goal,
                            tool_name,
                            code_blocks,
                            current_node,
                            parallel_verification=self.parallel_context_verification,
                            verification_max_workers=self.verification_max_workers,
                        )
                elif "generalist_solution_generator" in tool_name.lower():
                    if len(results) == 0:
                        direct_output = self.planner.direct_generate_output(
                            question,
                            image_path,
                            path_images,
                            memory_text,
                        )
                        break
                    else:
                        current_action = self.planner.verificate_context_single(
                            question,
                            image_path,
                            name_list,
                            self.executor.globals,
                            sub_goal,
                            tool_name,
                            code_blocks,
                            current_node,
                            parallel_verification=self.parallel_context_verification,
                            verification_max_workers=self.verification_max_workers,
                        )
                elif "depth" in tool_name.lower():
                    current_action = self.planner.verificate_context_single(
                        question,
                        image_path,
                        name_list,
                        self.executor.globals,
                        sub_goal,
                        tool_name,
                        code_blocks,
                        current_node,
                        parallel_verification=self.parallel_context_verification,
                        verification_max_workers=self.verification_max_workers,
                    )
                if (
                    len(current_action) > 0
                ):  # and tool_name.lower() in ['object_detector_tool','zoom_in_image_tool','python_code_generator_tool']:
                    plan_next_step_or_answer = self.planner.plan_next_step_or_answer(
                        question,
                        image_path,
                        sub_goal,
                        tool_name,
                        current_action,
                        memory_text,
                        path_images,
                    )
                else:
                    flag = memory.search_node()
                    if flag:
                        plan_next_step_or_answer = {
                            "decision": "continue",
                            "flag": "no_answer",
                        }
                    else:
                        direct_output = self.planner.direct_generate_output(
                            question,
                            image_path,
                            path_images,
                            memory_text,
                        )
                        break

                if plan_next_step_or_answer["decision"] == "continue":
                    if current_node.tool_name != "generalist_solution_generator_tool":
                        new_plan = self.planner.expand_node(
                            question, image_path, memory, current_action, current_node
                        )

                        plan_list = [
                            s.strip() for s in new_plan.split("====") if s.strip()
                        ]
                        plan_list_with_step = []
                        for item in plan_list:
                            parts = [p.strip() for p in item.split("----") if p.strip()]
                            # Ensure we pass only the text starting at the first 'Step'
                            plan_list_with_step.append(
                                [
                                    part[part.find("Step") :].strip()
                                    if "Step" in part
                                    else part
                                    for part in parts
                                ]
                            )

                        parsed_steps = extract_pairs(
                            plan_list_with_step, planner.available_tools
                        )

                        if (
                            "flag" in plan_next_step_or_answer
                            and plan_next_step_or_answer["flag"] == "no_answer"
                        ):
                            memory.add_trace_new(
                                parsed_steps, current_node.prev.index, current_node.prev
                            )
                        else:
                            memory.add_trace_new(
                                parsed_steps, current_node.index, current_node
                            )

                    next_action = self.planner.replan(
                        question, image_path, memory, plan_next_step_or_answer
                    )

                    tool_name = next_action["Tool name"]
                    sub_goal = next_action["Sub_goal"]

                    try:
                        relevant_index = ast.literal_eval(next_action["relevant_index"])
                        if not isinstance(relevant_index, list):
                            relevant_index = []
                    except Exception:
                        relevant_index = []

                    next_image = next_action["Input"]
                    if next_image == "original image":
                        parent_idx = 0
                        trace_action = [
                            {
                                "sub_goal": sub_goal,
                                "tool_name": tool_name,
                                "input_image_raw": next_action["Input"],
                                "input_image": next_action["Input"],
                            }
                        ]
                    else:
                        try:
                            next_image = int(next_image.split("node")[-1].strip())
                        except Exception:
                            next_image = 0
                        parent_idx = next_image
                        parent_node = memory.all_list[next_image - 1]

                        next_action["Input"] = (
                            f"generated image from {list(parent_node.labels)[0]}"
                        )

                        trace_action = [
                            {
                                "sub_goal": sub_goal,
                                "tool_name": tool_name,
                                "input_image_raw": next_action["Input"],
                                "input_image": next_action["Input"],
                            }
                        ]

                    memory.add_trace(trace_action)
                    current_node = memory.node_dedup[(tool_name, parent_idx)]
                    sub_goal = next_action["Sub_goal"]
                    step_count += 1
                    if (
                        next_image == "original image"
                        and tool_name == "Generalist_Solution_Generator_Tool"
                    ):
                        direct_output = self.planner.direct_generate_output(
                            question,
                            image_path,
                            path_images,
                            memory_text,
                        )
                        break
                    else:
                        continue
                else:
                    final = self.planner.try_generate_output(
                        question,
                        image_path,
                        sub_goal,
                        tool_name,
                        current_action,
                        memory_text,
                        path_images,
                    )
                    direct_output = final

                    stop_signature = True
                    break

            action_all = []
            tool_all = []
            for node in memory.all_list:
                step_count += 1
                action_all.append(node.action)
                tool_all.append(
                    node.tool_name + "\n" + node.sub_goal + "\n" + "\n".join(node.code)
                )
            # Add memory and statistics to json_data

            json_data.update(
                {
                    "step_count": step_count,
                    "Action": action_all,
                    "Tool": tool_all,
                    "execution_time": round(time.time() - start_time, 2),
                }
            )

            json_data["final_output"] = direct_output
        # Save results
        json_data["model"] = self.planner.llm_engine_name
        json_data["tmp_answer"] = plan_next_step_or_answer

        tokens = summary()
        json_data["token"] = tokens

        with open(output_file, "w", encoding="utf-8") as f:
            f.write(safe_json_dumps(json_data))
            print(f"\n==>Output saved to: {output_file}")
