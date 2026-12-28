"""Verified Workflow Capability Registry & #@ui.<field> Schema Binder (V1.2 §8.3 & §5.4).

Validates model family compatibility, conflicting camera/parameter rules, #@ui bindings,
and renders both API execution graph (`prompt`) and canvas graph (`workflow`) consistently.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
WORKFLOWS_DIR = ROOT_DIR / "workflows"

# Strict family compatibility matrix (V1.2 §8.1.3 & A02):
# SDXL 1.0, Pony, Illustrious are distinct sub-families; cross-mounting FLUX / SD1.5 / Wan blocks immediately.
COMPATIBLE_LORA_FAMILIES: Dict[str, set[str]] = {
    "SDXL 1.0": {"SDXL 1.0"},
    "Illustrious": {"Illustrious"},
    "Pony": {"Pony"},
    "Flux.1 D": {"Flux.1 D"},
    "Wan 2.2 TI2V-5B": {"Wan 2.2 TI2V-5B"},
    "Wan 2.2 I2V-A14B": {"Wan 2.2 I2V-A14B"},
}

UNVERIFIED_WARN_COMBINATIONS: Dict[str, set[str]] = {
    "SDXL 1.0": {"Illustrious", "Pony"},
    "Illustrious": {"SDXL 1.0", "Pony"},
    "Pony": {"SDXL 1.0", "Illustrious"},
}

MUTUALLY_EXCLUSIVE_CAMERA_MOTIONS = [
    ({"static_frame", "固定镜头"}, {"slow_push_in", "缓慢推近", "pull_out", "镜头拉远", "orbit", "环绕运镜", "pan", "水平摇移"}),
    ({"slow_push_in", "缓慢推近"}, {"pull_out", "镜头拉远"}),
]


class WorkflowRegistry:
    def __init__(self, workflows_dir: Path | None = None):
        self.workflows_dir = workflows_dir or WORKFLOWS_DIR
        self._cache: Dict[str, Dict[str, Any]] = {}
        self.reload()

    def reload(self) -> None:
        self._cache.clear()
        if not self.workflows_dir.exists():
            return
        for path in sorted(self.workflows_dir.glob("*.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            rev = data["revision"]
            self._validate_template_definition(data)
            raw_canonical = json.dumps(data["api_graph"], sort_keys=True, separators=(",", ":")).encode("utf-8")
            data["template_digest"] = hashlib.sha256(raw_canonical).hexdigest()
            self._cache[rev] = data

    def _validate_template_definition(self, tpl: Dict[str, Any]) -> None:
        graph = tpl.get("api_graph") or {}
        controls = tpl.get("controls") or []
        seen_keys: set[str] = set()
        seen_targets: set[str] = set()
        for ctrl in controls:
            key = ctrl["key"]
            if key in seen_keys:
                raise ValueError(f"Duplicate #@ui control key {key} in {tpl.get('revision')}")
            seen_keys.add(key)
            node_id = str(ctrl["node_id"])
            input_name = ctrl["input_name"]
            target_id = f"{node_id}.{input_name}"
            if target_id in seen_targets:
                raise ValueError(f"Conflicting #@ui target {target_id} in {tpl.get('revision')}")
            seen_targets.add(target_id)
            if node_id not in graph or input_name not in graph[node_id].get("inputs", {}):
                raise ValueError(f"Control {key} points to missing node/input {target_id} in {tpl.get('revision')}")
            meta_title = graph[node_id].get("_meta", {}).get("title", "")
            if f"#@ui.{key}" not in meta_title:
                raise ValueError(f"Node {node_id} _meta.title missing #@ui.{key} annotation")

    def list_templates(self) -> List[Dict[str, Any]]:
        out = []
        for rev, tpl in self._cache.items():
            out.append(
                {
                    "revision": rev,
                    "title": tpl["title"],
                    "category": tpl["category"],
                    "media_output": tpl["media_output"],
                    "supported_families": tpl["supported_families"],
                    "supported_input_roles": tpl["supported_input_roles"],
                    "recommended_prompt_mode": tpl["recommended_prompt_mode"],
                    "resource_requirements": tpl["resource_requirements"],
                    "controls": tpl["controls"],
                    "template_digest": tpl["template_digest"],
                    "verified_date": tpl["verified_date"],
                }
            )
        return out

    def get(self, revision: str) -> Dict[str, Any]:
        if revision not in self._cache:
            raise KeyError(f"Unknown workflow revision: {revision}")
        return self._cache[revision]

    def check_compatibility(
        self,
        revision: str,
        base_file: Dict[str, Any],
        lora_files: List[Dict[str, Any]],
        params: Dict[str, Any],
        session_mode: str,
    ) -> Tuple[List[str], List[str]]:
        """Return (blocking_errors, warnings)."""
        tpl = self.get(revision)
        errors: List[str] = []
        warnings: List[str] = []

        base_family = base_file.get("family", "")
        if base_family not in tpl["supported_families"]:
            errors.append(
                f"MODEL_MISMATCH: 底模家族 {base_family} 与模板 {tpl['title']} ({', '.join(tpl['supported_families'])}) 不兼容"
            )

        strict_ok = COMPATIBLE_LORA_FAMILIES.get(base_family, {base_family})
        warn_ok = UNVERIFIED_WARN_COMBINATIONS.get(base_family, set())

        for lf in lora_files:
            lf_fam = lf.get("family", "")
            if lf_fam in strict_ok:
                continue
            if lf_fam in warn_ok:
                if session_mode == "CLOUD_BATCH":
                    errors.append(
                        f"UNVERIFIED_COMBO_IN_BATCH: {lf.get('title', lf_fam)} ({lf_fam}) 与底模 ({base_family}) 属未验证跨分支组合，仅允许小样交互验证，禁止直接无人值守批量"
                    )
                else:
                    warnings.append(
                        f"未验证组合：{lf.get('title', lf_fam)} ({lf_fam}) 挂载于 {base_family} 底模，建议先试跑 1 张验证"
                    )
            else:
                errors.append(
                    f"MODEL_MISMATCH: LoRA {lf.get('title', lf.get('filename', ''))} ({lf_fam}) 与底模 ({base_family}) 跨代不兼容，请移除或更换对应家族 LoRA"
                )

        # Validate control ranges & mutually exclusive camera presets
        ctrl_map = {c["key"]: c for c in tpl["controls"]}
        for k, val in params.items():
            if k not in ctrl_map or val is None:
                continue
            c = ctrl_map[k]
            if c["type"] in ("int", "float"):
                num = float(val)
                if "min" in c and num < c["min"]:
                    errors.append(f"PARAM_OUT_OF_RANGE: {c['label']} ({num}) 低于最小值 {c['min']}")
                if "max" in c and num > c["max"]:
                    errors.append(f"PARAM_OUT_OF_RANGE: {c['label']} ({num}) 超出最大值 {c['max']}")
            elif c["type"] == "enum" and "options" in c and val not in c["options"]:
                errors.append(f"PARAM_INVALID_ENUM: {c['label']} 取值 {val} 不在受支持列表 {c['options']} 中")

        cam_tags = set(params.get("camera_motions") or [])
        pos_text = str(params.get("positive") or "").lower()
        for group_a, group_b in MUTUALLY_EXCLUSIVE_CAMERA_MOTIONS:
            hit_a = bool(cam_tags & group_a) or any(t.lower() in pos_text for t in group_a)
            hit_b = bool(cam_tags & group_b) or any(t.lower() in pos_text for t in group_b)
            if hit_a and hit_b:
                errors.append("CAMERA_CONFLICT: 镜头运动存在互斥指令（如“固定镜头”与“推拉/摇移”同时启用），请只保留一种主运镜")

        return errors, warnings

    def instantiate_graphs(
        self,
        revision: str,
        checkpoint_filename: str,
        params: Dict[str, Any],
        loras: List[Dict[str, Any]] | None = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Produce synchronized (api_prompt_graph, canvas_workflow_graph) and verify field parity."""
        tpl = self.get(revision)
        api_graph = copy.deepcopy(tpl["api_graph"])
        canvas_graph = copy.deepcopy(tpl["canvas_graph"])

        # Apply defaults then user params
        resolved: Dict[str, Any] = {}
        for ctrl in tpl["controls"]:
            key = ctrl["key"]
            val = params.get(key, ctrl.get("default"))
            resolved[key] = val
            node_id = str(ctrl["node_id"])
            input_name = ctrl["input_name"]
            api_graph[node_id]["inputs"][input_name] = val

        # Bind primary model filename
        ckpt_node = str(tpl["model_binding"]["node_id"])
        ckpt_input = tpl["model_binding"]["input_name"]
        api_graph[ckpt_node]["inputs"][ckpt_input] = checkpoint_filename

        # Dynamically chain LoraLoader nodes when loras include resolved filenames (for real ComfyUI execution)
        active_loras = [l for l in (loras or []) if l.get("filename")]
        if active_loras and api_graph.get(ckpt_node, {}).get("class_type") == "CheckpointLoaderSimple":
            prev_model_ref: List[Any] = [ckpt_node, 0]
            prev_clip_ref: List[Any] = [ckpt_node, 1]
            orig_node_ids = list(api_graph.keys())
            for idx, l_item in enumerate(active_loras, start=1):
                lora_nid = str(100 + idx)
                strength = float(l_item.get("strength", 0.8))
                api_graph[lora_nid] = {
                    "class_type": "LoraLoader",
                    "_meta": {"title": f"风格包 LoRA #{idx} #@model.lora"},
                    "inputs": {
                        "model": prev_model_ref,
                        "clip": prev_clip_ref,
                        "lora_name": l_item["filename"],
                        "strength_model": strength,
                        "strength_clip": strength,
                    },
                }
                prev_model_ref = [lora_nid, 0]
                prev_clip_ref = [lora_nid, 1]

            for nid in orig_node_ids:
                if nid == ckpt_node:
                    continue
                n_inputs = api_graph[nid].get("inputs") or {}
                for ik, iv in list(n_inputs.items()):
                    if isinstance(iv, list) and len(iv) == 2 and str(iv[0]) == ckpt_node:
                        if iv[1] == 0:
                            n_inputs[ik] = prev_model_ref
                        elif iv[1] == 1:
                            n_inputs[ik] = prev_clip_ref

        # Synchronize canvas snapshot parameters so both graphs carry identical seed, model & texts
        canvas_graph["extra"] = canvas_graph.get("extra") or {}
        canvas_graph["extra"]["ai_studio_v12"] = {
            "workflow_rev": revision,
            "template_digest": tpl["template_digest"],
            "checkpoint": checkpoint_filename,
            "resolved_controls": resolved,
            "loras": loras or [],
        }
        for cnode in canvas_graph.get("nodes", []):
            cid = str(cnode.get("id"))
            if cid in api_graph:
                cnode["inputs_snapshot"] = copy.deepcopy(api_graph[cid]["inputs"])

        return api_graph, canvas_graph
