#!/usr/bin/env python3
"""Export/import llama-swap model blocks as standalone recipe files.

A recipe file is a single model's config.yaml block (cmd/ttl/checkEndpoint/
proxy/endpoint/etc.) plus a bit of export metadata, saved under recipes/ so
a known-working model config can be versioned, diffed, and shared without
hand-editing the live llama-swap config.yaml.

    recipe_tool.py export <model-name>     # config.yaml -> recipes/<model>.yaml
    recipe_tool.py import <recipe-file>    # recipes/<model>.yaml -> config.yaml (dry-run by default)
    recipe_tool.py import <recipe-file> --apply   # actually write it (backs up config.yaml first)
    recipe_tool.py import-sparkrun <sparkrun-recipe.yaml> [--as NAME] [--apply]
                                            # translate an upstream sparkrun/spark-arena
                                            # recipe.yaml (https://sparkrun.dev/recipes/format/)
                                            # into a llama-swap model block
    recipe_tool.py list                    # list recipes/ contents

Round-trips comments and block-scalar (">"/"|") formatting in config.yaml via
ruamel.yaml, so importing/exporting doesn't scramble the surrounding file.
"""
import argparse
import datetime
from collections.abc import Mapping
import tempfile
import os
import re
import shlex
import shutil
import sys

try:
    from ruamel.yaml import YAML
    from ruamel.yaml.error import YAMLError
    from ruamel.yaml.comments import CommentedMap, CommentedSeq
except ImportError:
    sys.exit("error: this tool needs ruamel.yaml — install with: pip install ruamel.yaml")

yaml = YAML()
yaml.preserve_quotes = True
yaml.width = 4096  # don't rewrap long docker-run cmd lines
yaml.indent(mapping=2, sequence=2, offset=0)

RECIPE_VERSION = "1"


def strip_comments(obj):
    """Drop ruamel's attached comments (they bleed in from neighboring keys
    when a CommentedMap sub-block is dumped in isolation) while keeping
    scalar-string subtypes (FoldedScalarString/LiteralScalarString), which
    are plain str subclasses and carry their own block-style formatting.
    """
    if isinstance(obj, CommentedMap):
        return {k: strip_comments(v) for k, v in obj.items()}
    if isinstance(obj, CommentedSeq):
        return [strip_comments(v) for v in obj]
    return obj


def load(path):
    with open(path) as f:
        return yaml.load(f)


def dump(data, path_or_stream):
    if hasattr(path_or_stream, "write"):
        yaml.dump(data, path_or_stream)
    else:
        with open(path_or_stream, "w") as f:
            yaml.dump(data, f)


def cmd_export(args):
    cfg = load(args.config)
    models = cfg.get("models") or {}
    if args.model not in models:
        sys.exit(f"error: model '{args.model}' not found in {args.config}")

    block = strip_comments(models[args.model])
    recipe = {
        "recipe_version": RECIPE_VERSION,
        "name": args.model,
        "exported_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "source": os.path.relpath(args.config),
        "model": block,
    }

    os.makedirs(args.recipes_dir, exist_ok=True)
    out_path = os.path.join(args.recipes_dir, f"{args.model}.yaml")
    if os.path.exists(out_path) and not args.force:
        sys.exit(f"error: {out_path} already exists (use --force to overwrite)")

    dump(recipe, out_path)
    print(f"exported: {out_path}")


def preview_or_apply(config_path, name, block, apply):
    """Shared diff/write logic for both `import` and `import-sparkrun`."""
    cfg = load(config_path)
    models = cfg.setdefault("models", {})
    existing_raw = models.get(name)
    existing = strip_comments(existing_raw) if existing_raw is not None else None

    if existing == block:
        print(f"no changes: '{name}' already matches")
        return

    if not apply:
        print(f"--- current models.{name} ({config_path}) ---")
        if existing is None:
            print("(not present)")
        else:
            dump({name: existing}, sys.stdout)
        print(f"\n--- new models.{name} ---")
        dump({name: block}, sys.stdout)
        print(f"\n(dry run — rerun with --apply to write this into {config_path})")
        return

    backup = f"{config_path}.bak.{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    shutil.copy2(config_path, backup)

    # Mutate the existing submap in place rather than replacing it outright —
    # ruamel can attach trailing/neighboring file comments to a submap object
    # itself, so swapping in a fresh plain dict silently drops unrelated
    # comments that happened to live right after this model's block.
    if isinstance(existing_raw, CommentedMap):
        existing_raw.clear()
        for k, v in block.items():
            existing_raw[k] = v
    else:
        models[name] = block

    dump(cfg, config_path)
    print(f"applied: models.{name} updated in {config_path}")
    print(f"backup saved: {backup}")


def cmd_import(args):
    recipe = load(args.recipe)
    name = recipe.get("name")
    block = strip_comments(recipe.get("model"))
    if not name or block is None:
        sys.exit(f"error: {args.recipe} is missing required 'name' or 'model' field")
    preview_or_apply(args.config, name, block, args.apply)


SUPPORTED_SPARKRUN_RUNTIMES = ("vllm", "llama-cpp")


def fail(message):
    raise ValueError(message)


def mapping(value, label):
    if not isinstance(value, Mapping):
        fail(f"{label} must be a YAML mapping")
    return value


def build_block_from_sparkrun(recipe, name, network, hf_cache):
    """Convert a single-node recipe into a Docker argv command, never a shell."""
    mapping(recipe, "recipe")
    allowed = {"recipe_version", "model", "runtime", "container", "defaults", "env",
               "command", "metadata", "runtime_version", "mode", "min_nodes",
               "max_nodes", "solo_only", "cluster_only"}
    unsupported = set(recipe) - allowed
    if unsupported:
        fail("unsupported recipe fields: " + ", ".join(sorted(map(str, unsupported))))
    if (recipe.get("cluster_only") or recipe.get("mode") == "cluster"
            or recipe.get("min_nodes", 1) != 1):
        fail("only single-node recipes are supported")
    runtime = recipe.get("runtime")
    if runtime not in SUPPORTED_SPARKRUN_RUNTIMES:
        fail("supported runtimes: " + ", ".join(SUPPORTED_SPARKRUN_RUNTIMES))
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
        fail("model name must contain only letters, digits, dots, underscores and hyphens")
    image = recipe.get("container")
    if not isinstance(image, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_./:@-]*", image):
        fail("container must be a Docker image reference")
    model = recipe.get("model")
    if not isinstance(model, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_./:-]*", model):
        fail("model must be a Hugging Face repository or GGUF selector; local paths are unsupported")
    defaults = dict(mapping(recipe.get("defaults", {}), "defaults"))
    if defaults.get("tensor_parallel", 1) != 1 or defaults.get("pipeline_parallel", 1) != 1:
        fail("only tensor/pipeline parallelism 1 is supported")
    env = mapping(recipe.get("env", {}), "env")
    if any(re.fullmatch(r"(?:hf_)?token|.*secret.*|.*password.*|.*api.?key.*", str(key), re.I) for key in defaults):
        fail("credentials must not be embedded in defaults")
    if any("${" in str(value) for value in defaults.values()):
        fail("defaults cannot contain environment or llama-swap macro expansion")
    variables = dict(defaults, model=model, port="${PORT}", host="${host}")
    command = recipe.get("command")
    if command is None:
        if runtime != "vllm":
            fail("llama-cpp requires an explicit llama-server command using -hf")
        # shortcut: generated commands cover scalar vLLM defaults; custom syntax needs an explicit command.
        argv = ["vllm", "serve", model]
        for key, value in defaults.items():
            if key in {"port", "host"}:
                continue
            if not isinstance(key, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", key):
                fail("invalid defaults key")
            flag = "--" + key.replace("_", "-")
            if isinstance(value, bool):
                if value:
                    argv.append(flag)
            elif isinstance(value, (str, int, float)):
                argv.extend([flag, str(value)])
            else:
                fail("generated vLLM defaults must be scalar values")
    else:
        if not isinstance(command, str) or not command.strip():
            fail("command must be a nonempty string")
        flat = re.sub(r"\\\s*\n\s*", " ", command).strip()
        if re.search(r"[;|&<>`\n]", flat) or "$" in flat:
            fail("shell commands and environment expansion are unsupported")
        try:
            argv = shlex.split(flat)
        except ValueError:
            fail("invalid command quoting")
        def substitute(match):
            key = match.group(1)
            if key not in variables or not isinstance(variables[key], (str, int, float, bool)):
                fail(f"undefined or nonscalar placeholder {{{key}}}")
            return str(variables[key])
        argv = [re.sub(r"\{([A-Za-z_][A-Za-z0-9_]*)\}", substitute, arg) for arg in argv]
    expected = ["vllm", "serve"] if runtime == "vllm" else ["llama-server"]
    if argv[:len(expected)] != expected:
        fail("command must start with " + " ".join(expected))
    if runtime == "vllm" and (len(argv) < 3 or argv[2].startswith("-")):
        fail("vLLM command must put the model immediately after vllm serve")
    if any(re.match(r"--(?:api-key|token|password|secret)(?:=|$)", arg) for arg in argv):
        fail("credentials must not be embedded in commands")
    for i, arg in enumerate(argv):
        flag, separator, value = arg.partition("=")
        if flag in {"-tp", "--tensor-parallel-size", "--pipeline-parallel-size", "--nnodes"}:
            value = value if separator else (argv[i + 1] if i + 1 < len(argv) else "")
            if value != "1":
                fail("only single-node parallelism 1 is supported")
    if runtime == "llama-cpp" and "-hf" not in argv and "--hf-repo" not in argv:
        fail("llama-cpp requires -hf/--hf-repo; local GGUF paths are unsupported")
    # Own routing flags, including literal recipe ports, so health checks use the assigned port.
    for flags, value in [({"--port"}, "${PORT}"), ({"--host"}, "${host}")]:
        indexes = [i for i, arg in enumerate(argv) if arg.split("=", 1)[0] in flags]
        for i in reversed(indexes):
            if "=" in argv[i]:
                del argv[i]
            elif i + 1 < len(argv):
                del argv[i:i + 2]
            else:
                fail("routing flag requires a value")
        argv.extend([next(iter(flags)), value])
    served_name = argv[2] if runtime == "vllm" else model
    if command is None:
        served_name = defaults.get("served_model_name", model)
    for i, arg in enumerate(argv):
        if arg == "--served-model-name" and i + 1 < len(argv):
            served_name = argv[i + 1]
        elif arg.startswith("--served-model-name="):
            served_name = arg.split("=", 1)[1]
    if runtime == "llama-cpp":
        argv.extend(["--alias", name])
        served_name = name
    if not isinstance(network, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]+", network):
        fail("invalid Docker network")
    if not os.path.isabs(hf_cache) or any(c in hf_cache for c in "\n\r:$"):
        fail("HF cache must be an absolute host path without colon or expansion")
    container_name = f"sparkrun-{name}-${{PORT}}"
    parts = ["docker", "run", "--rm", "--name", container_name,
             "--runtime", "nvidia", "--gpus", "all", "--ipc=host", "--network", network]
    for key, value in env.items():
        if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            fail("invalid environment variable name")
        if not isinstance(value, (str, int, float, bool)) or "${" in str(value) or "{config." in str(value) or "{launch." in str(value):
            fail("environment values must be literal scalars without templates")
        if re.search(r"token|secret|password|api.?key", key, re.I):
            fail("credentials must not be embedded in recipes")
        parts.extend(["-e", f"{key}={value}"])
    parts.extend(["-v", hf_cache + ":/root/.cache/huggingface", "--entrypoint", argv[0], image, *argv[1:]])
    return {"ttl": 0, "readyTimeout": 1200, "checkEndpoint": "/health",
            "useModelName": str(served_name), "cmd": shlex.join(parts),
            "cmdStop": shlex.join(["docker", "stop", container_name])}


def apply_stack(updates):
    """Stage and back up both configs; preserve bind-mounted inodes on write/rollback."""
    staged, backups, replaced = {}, {}, []
    try:
        for path, cfg in updates:
            with tempfile.NamedTemporaryFile(mode="w", dir=os.path.dirname(os.path.abspath(path)), delete=False) as f:
                staged[path] = f.name
                yaml.dump(cfg, f)
            shutil.copymode(path, staged[path])
            backup = path + ".bak." + datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            shutil.copy2(path, backup)
            backups[path] = backup
        for path, _ in updates:
            replaced.append(path)
            # Single-file Docker bind mounts keep the inode, so write in place.
            with open(staged[path], "rb") as source, open(path, "wb") as target:
                shutil.copyfileobj(source, target)
                target.flush()
                os.fsync(target.fileno())
    except Exception:
        for path in reversed(replaced):
            shutil.copy2(backups[path], path)
        raise
    finally:
        for temporary in staged.values():
            if os.path.exists(temporary):
                os.unlink(temporary)
    for path, backup in backups.items():
        print(f"updated: {path}; backup: {backup}")


def cmd_import_sparkrun(args):
    recipe = mapping(yaml.load(sys.stdin) if args.recipe == "-" else load(args.recipe), "recipe")
    defaults = mapping(recipe.get("defaults", {}), "defaults")
    name = args.as_name or defaults.get("served_model_name") or str(recipe.get("model") or "").split("/")[-1]
    block = build_block_from_sparkrun(recipe, name, args.network, args.hf_cache)
    if os.path.realpath(args.config) == os.path.realpath(args.litellm_config):
        fail("llama-swap and LiteLLM config paths must differ")
    swap = mapping(load(args.config), "llama-swap config")
    models = mapping(swap.setdefault("models", {}), "models")
    gateway = mapping(load(args.litellm_config), "LiteLLM config")
    entries = gateway.setdefault("model_list", [])
    if not isinstance(entries, list):
        fail("model_list must be a sequence")
    alias = {"model_name": name, "litellm_params": {"model": "openai/" + name,
             "api_base": "http://llama-swap:8080/v1", "api_key": "os.environ/LITELLM_MASTER_KEY", "drop_params": True}}
    matches = [entry for entry in entries if isinstance(entry, Mapping) and entry.get("model_name") == name]
    if name in models and strip_comments(models[name]) != block:
        fail(f"models.{name} already exists with different settings; choose --as NAME")
    if matches and matches != [alias]:
        fail(f"LiteLLM alias {name} already exists with different settings; choose --as NAME")
    updates = []
    if name not in models:
        models[name] = block
        updates.append((args.config, swap))
    if not matches:
        entries.append(alias)
        updates.append((args.litellm_config, gateway))
    if not updates:
        print(f"no changes: {name} already registered in both configs")
        return
    print(f"model: {name}; runtime: {recipe['runtime']}")
    if not args.apply:
        # Show only additions: existing configuration may contain credentials.
        dump({"llama-swap": {name: block}, "LiteLLM": alias}, sys.stdout)
        print("dry run; rerun with --apply to save both registrations")
        return
    apply_stack(updates)
    print("Saved on disk only. Activation requires approved: docker compose restart llama-swap litellm")
    print("Restart unloads active inference models. No service was restarted; no model was downloaded.")


def cmd_list(args):
    if not os.path.isdir(args.recipes_dir):
        print(f"(no recipes yet — {args.recipes_dir}/ does not exist)")
        return
    found = sorted(f for f in os.listdir(args.recipes_dir) if f.endswith(".yaml"))
    if not found:
        print(f"(no recipes in {args.recipes_dir}/)")
        return
    for fn in found:
        print(fn[:-5])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="llama-swap/config.yaml", help="path to llama-swap config.yaml")
    p.add_argument("--recipes-dir", default="recipes", help="directory to read/write recipe files")
    sub = p.add_subparsers(dest="action", required=True)

    pe = sub.add_parser("export", help="write a model's config.yaml block to a recipe file")
    pe.add_argument("model", help="model name (key under models: in config.yaml)")
    pe.add_argument("--force", action="store_true", help="overwrite an existing recipe file")
    pe.set_defaults(func=cmd_export)

    pi = sub.add_parser("import", help="apply a recipe file's block into config.yaml")
    pi.add_argument("recipe", help="path to a recipe .yaml file")
    pi.add_argument("--apply", action="store_true", help="write the change (default: dry-run diff only)")
    pi.set_defaults(func=cmd_import)

    ps = sub.add_parser(
        "import-sparkrun",
        help="translate an upstream sparkrun/spark-arena recipe.yaml into a config.yaml model block",
    )
    ps.add_argument("recipe", help="path to a sparkrun recipe, or - to paste YAML on stdin")
    ps.add_argument("--litellm-config", default="LiteLLM/config.yaml", help="LiteLLM config to register the model in")
    ps.add_argument("--dry-run", action="store_true", help="preview only (the default)")
    ps.add_argument("--as", dest="as_name", default=None, help="model name to use in config.yaml (default: served_model_name or the HF repo's last path segment)")
    ps.add_argument("--network", default="container:llama-swap", help="docker --network value (default: container:llama-swap)")
    ps.add_argument("--hf-cache", default=os.path.expanduser("~/.cache/huggingface"), help="host path to mount as the container's HF cache (default: ~/.cache/huggingface)")
    ps.add_argument("--apply", action="store_true", help="write the change (default: dry-run diff only)")
    ps.set_defaults(func=cmd_import_sparkrun)

    pl = sub.add_parser("list", help="list available recipe files")
    pl.set_defaults(func=cmd_list)

    args = p.parse_args()
    if getattr(args, "dry_run", False) and args.apply:
        p.error("--dry-run and --apply cannot be combined")
    try:
        args.func(args)
    except YAMLError:
        sys.exit("error: invalid YAML (details omitted to avoid exposing recipe/config secrets)")
    except (ValueError, OSError) as exc:
        sys.exit(f"error: {exc}")


if __name__ == "__main__":
    main()
