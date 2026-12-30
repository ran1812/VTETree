import os
from typing import Any, Dict, List, Optional, Union


class Memory:
    def __init__(self):
        self.query: Optional[str] = None
        self.files: List[Dict[str, str]] = []
        self.actions: Dict[str, Dict[str, Any]] = {}
        self._init_file_types()

    def set_query(self, query: str) -> None:
        if not isinstance(query, str):
            raise TypeError("Query must be a string")
        self.query = query

    def clean_memory(self) -> None:
        """Clears the memory by resetting the query, files, and actions."""
        self.query = None
        self.files = []
        self.actions = {}

    def _init_file_types(self):
        self.file_types = {
            "image": [".jpg", ".jpeg", ".png", ".gif", ".bmp"],
            "text": [".txt", ".md"],
            "document": [".pdf", ".doc", ".docx"],
            "code": [".py", ".js", ".java", ".cpp", ".h"],
            "data": [".json", ".csv", ".xml"],
            "spreadsheet": [".xlsx", ".xls"],
            "presentation": [".ppt", ".pptx"],
        }
        self.file_type_descriptions = {
            "image": "An image file ({ext} format) provided as context for the query",
            "text": "A text file ({ext} format) containing additional information related to the query",
            "document": "A document ({ext} format) with content relevant to the query",
            "code": "A source code file ({ext} format) potentially related to the query",
            "data": "A data file ({ext} format) containing structured data pertinent to the query",
            "spreadsheet": "A spreadsheet file ({ext} format) with tabular data relevant to the query",
            "presentation": "A presentation file ({ext} format) with slides related to the query",
        }

    def _get_default_description(self, file_name: str) -> str:
        _, ext = os.path.splitext(file_name)
        ext = ext.lower()

        for file_type, extensions in self.file_types.items():
            if ext in extensions:
                return self.file_type_descriptions[file_type].format(ext=ext[1:])

        return f"A file with {ext[1:]} extension, provided as context for the query"

    def add_file(
        self,
        file_name: Union[str, List[str]],
        description: Union[str, List[str], None] = None,
    ) -> None:
        if isinstance(file_name, str):
            file_name = [file_name]

        if description is None:
            description = [self._get_default_description(fname) for fname in file_name]
        elif isinstance(description, str):
            description = [description]

        if len(file_name) != len(description):
            raise ValueError("The number of files and descriptions must match.")

        for fname, desc in zip(file_name, description):
            self.files.append({"file_name": fname, "description": desc})

    def add_action(
        self,
        step_count: int,
        tool_name: str,
        sub_goal: str,
        command: str,
        result: Any,
        output: Any,
    ) -> None:
        action = {
            "tool_name": tool_name,
            "sub_goal": sub_goal,
            "command": command,
            "result": result,
            "verify_instruction": output,
        }
        step_name = f"Action Step {step_count}"
        self.actions[step_name] = action

    def get_query(self) -> Optional[str]:
        return self.query

    def get_files(self) -> List[Dict[str, str]]:
        return self.files

    def get_actions(self) -> Dict[str, Dict[str, Any]]:
        return self.actions


class Action_atom:
    def __init__(self, tool_name, sub_goal, input_image=None, index=-1):
        self.next = []
        self.tool_name = tool_name
        self.sub_goal = sub_goal
        self.code = ""
        self.input_image = input_image  # canonical input image key (e.g., 'original image' or 'generated image from Plan x Step y')
        self.prev = None
        self.explore = False
        self.further = True
        self.action = []
        self.labels = set()  # optional: step labels that map to this node
        self.index = index

    def add_avaliable_result(self, index, command, result, analysis):
        action_atom = {
            "index": index,
            "command": command,
            "result": result,
            "analysis": analysis,
        }
        self.action.append(action_atom)


class MemoryTree:
    def __init__(self):
        self.base_node = Action_atom(None, None, input_image="original image", index=0)
        self.base_node.explore = True
        self.all_list = []
        # For dependency resolution and dedup
        self.label_to_node = {"original image": self.base_node}
        self.index_to_node = {0: self.base_node}
        self.node_dedup = {}

    def clean_memory(self) -> None:
        """Clears the memory by resetting the query, files, and actions."""
        self.base_node = Action_atom(None, None, input_image="original image", index=0)
        self.base_node.explore = True
        self.all_list = []
        self.label_to_node = {"original image": self.base_node}
        self.index_to_node = {0: self.base_node}
        self.node_dedup = {}

    def add_trace(self, steps: list) -> None:
        """
        Build a dependency-aware tree from parsed steps across all plans.
        Deduplicate nodes by (tool_name, input_image). Merge sub_goals when deduped.

        Each step dict requires: plan, step, sub_goal, tool_name, input_image, label
        input_image is canonical: 'original image' or 'generated image from <Plan x Step y>'
        """
        # Ensure base is registered
        self.label_to_node["original image"] = self.base_node

        # Helper to resolve parent by input_image key
        def resolve_parent(input_image: str):
            if input_image == "original images":
                return self.base_node, "original image", 0
            # input_image like 'generated image from Plan 2 Step 1'
            ref = input_image.replace("generated images from", "").strip()
            # Canonical key is full phrase
            parent_key = f"generated images from {ref}"
            parent_node = self.label_to_node.get(ref) or self.label_to_node.get(
                parent_key
            )
            # Fallback: also allow using the phrase itself
            if parent_node is None:
                parent_node = self.label_to_node.get(input_image)
            return (
                parent_node or self.base_node,
                (ref if parent_node else "original images"),
                (parent_node.index if parent_node else 0),
            )

        # Two passes: (1) create/attach nodes in order; (2) nothing else needed as we map each label to a node
        for s in steps:
            tool_name = s.get("tool_name")
            sub_goal = s.get("sub_goal")
            label = s.get("label")
            input_image = s.get("input_image", "original image")
            if label is None:
                label = f"Node {len(self.all_list) + 1}"

            parent_node, parent_key, parent_index = resolve_parent(input_image)
            # Dedup key: (tool, canonical parent identifier)
            dedup_parent_id = parent_index
            node_key = (tool_name, dedup_parent_id)

            if node_key in self.node_dedup:
                node = self.node_dedup[node_key]
                node.sub_goal += " " + sub_goal
            else:
                new_index = len(self.all_list) + 1
                node = Action_atom(
                    tool_name, sub_goal, input_image=dedup_parent_id, index=new_index
                )
                self.index_to_node[new_index] = node
                node.prev = parent_node
                parent_node.next.append(node)
                self.all_list.append(node)
                self.node_dedup[node_key] = node

            # Map this step label to the node so later references can use it
            if label:
                self.label_to_node[label] = node
                # Also map the canonical 'generated image from <label>' to this node
                self.label_to_node[f"generated image from {label}"] = node
            node.labels.add(label)

    def add_trace_new(self, steps: list, parent_idx: int, parent_node) -> None:
        """
        Build a dependency-aware tree from parsed steps across all plans.
        Deduplicate nodes by (tool_name, input_image). Merge sub_goals when deduped.

        Each step dict requires: plan, step, sub_goal, tool_name, input_image, label
        input_image is canonical: 'original image' or 'generated image from <Plan x Step y>'
        """
        # Ensure base is registered
        self.label_to_node["original image"] = self.base_node
        # Two passes: (1) create/attach nodes in order; (2) nothing else needed as we map each label to a node
        for s in steps:
            tool_name = s.get("tool_name")
            sub_goal = s.get("sub_goal")
            label = s.get("label")
            s.get("input_image", "original image")
            if label is None:
                label = f"Node {len(self.all_list) + 1}"

            parent_index = parent_idx

            dedup_parent_id = parent_index
            node_key = (tool_name, dedup_parent_id)

            if node_key in self.node_dedup:
                node = self.node_dedup[node_key]
                node.sub_goal = sub_goal
            else:
                new_index = len(self.all_list) + 1
                node = Action_atom(
                    tool_name, sub_goal, input_image=dedup_parent_id, index=new_index
                )
                self.index_to_node[new_index] = node
                node.prev = parent_node
                parent_node.next.append(node)
                self.all_list.append(node)
                self.node_dedup[node_key] = node

            # Map this step label to the node so later references can use it
            if label:
                self.label_to_node[label] = node
                # Also map the canonical 'generated image from <label>' to this node
                self.label_to_node[f"generated image from {label}"] = node
            node.labels.add(label)
        for i in parent_node.next:
            pass

    def visualize(self):
        lst = []
        for i in self.base_node.next:
            lst.append(i)

        for i in lst:
            for j in i.next:
                pass

    def switch_node(self, node):
        node.further = False
        new_node = node.prev
        for i in new_node.next:
            if i.explore:
                continue
            return i
        return None

    def search_node(self):
        nodes = self.traverse(order="bfs", include_base=True)
        for node in nodes:
            idx = getattr(node, "index", None)
            if idx == 0:
                continue
            parent = getattr(node, "prev", None)

            if node.explore:
                continue
            else:
                parent_ready = True
                if parent is not None:
                    parent_ready = getattr(parent, "explore", False) and bool(
                        getattr(parent, "action", []) or parent.index == 0
                    )
                if parent_ready:
                    return True
        return False

    def traverse(self, order: str = "bfs", include_base: bool = True):
        """
        Traverse the memory tree and return a list of nodes in the given order.

        Args:
            order: 'bfs' or 'dfs'. Defaults to 'bfs'.
            include_base: whether to include the base (root) node. Defaults to True.

        Returns:
            List[Action_atom]: the nodes visited in order.
        """
        if order not in ("bfs", "dfs"):
            raise ValueError("order must be 'bfs' or 'dfs'")
        if self.base_node is None:
            return []

        result = []
        if order == "bfs":
            from collections import deque

            dq = deque([self.base_node])
            while dq:
                node = dq.popleft()
                if include_base or node is not self.base_node:
                    result.append(node)
                for child in node.next:
                    dq.append(child)
        else:
            stack = [self.base_node]
            while stack:
                node = stack.pop()
                if include_base or node is not self.base_node:
                    result.append(node)
                # maintain left-to-right order
                for child in reversed(node.next):
                    stack.append(child)
        return result

    def traverse_summary(self, order: str = "bfs", include_base: bool = True):
        """
        Traverse and return a lightweight summary per node.

        Returns a list of dicts with keys: tool_name, sub_goal, input_image, num_actions, labels.
        """
        nodes = self.traverse(order=order, include_base=include_base)
        summaries = []
        for n in nodes:
            summaries.append(
                {
                    "tool_name": n.tool_name,
                    "sub_goal": n.sub_goal,
                    "index": n.index,
                    "input_image": getattr(n, "input_image", None),
                    "num_actions": len(getattr(n, "action", []) or []),
                    "labels": sorted(list(getattr(n, "labels", set())))
                    if hasattr(n, "labels")
                    else [],
                    "action": n.action,
                }
            )
        return summaries
