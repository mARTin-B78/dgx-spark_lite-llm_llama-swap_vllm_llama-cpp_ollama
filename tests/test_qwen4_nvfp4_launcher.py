"""Capture launcher arguments without Docker, GPU, or shared-service changes."""
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

source = Path(__file__).resolve().parents[1] / "llama-swap/scripts/launch-qwen4-35b-a3b-nvfp4-dflash2.sh"
with tempfile.TemporaryDirectory() as directory:
    root = Path(directory)
    (root / "scripts").mkdir()
    launcher = root / "scripts" / source.name
    shutil.copyfile(source, launcher)
    wait_log = root / "wait.txt"
    (root / "scripts/lib-wait-mem-stable.sh").write_text(
        f'wait_for_gmem_release() {{ printf "%s %s\\n" "$1" "$2" > "{wait_log}"; }}\n'
    )
    (root / "scripts/guard-large-model.sh").write_text(
        "#!/bin/bash\npython3 -c 'import json,sys; print(json.dumps(sys.argv[1:]))' \"$@\"\n"
    )
    subprocess.run(["bash", "-n", str(launcher)], check=True)
    args = json.loads(subprocess.check_output(["bash", str(launcher), "8123", "127.0.0.1"], text=True))
    assert wait_log.read_text().strip() == "46000000 30"
    assert args[:2] == ["vllm-qwen4-35b-a3b-nvfp4-dflash2-8123", "44"]
    assert any(a.startswith("myllmbox/qwen4-35b-a3b-vllm@sha256:1165ebc90b8e0b4aadcf381649a51fc00723a58168e7f31b7bd1373b69ee9e6b") for a in args)
    for flag, value in {"--served-model-name": "Qwen4-35B-A3B-NVFP4-DFlash2", "--port": "8123", "--host": "127.0.0.1",
                        "--kv-cache-dtype": "nvfp4", "--gpu-memory-utilization": "0.38", "--max-num-seqs": "4",
                        "--kv-cache-memory-bytes": "6000000000", "--max-model-len": "131072"}.items():
        assert args[args.index(flag) + 1] == value, flag
    # Safe ceiling on GB10 unified memory (gb10-memory-arch: 0.78) and no GPU-resident n-gram table.
    assert float(args[args.index("--gpu-memory-utilization") + 1]) <= 0.78
    assert json.loads(args[args.index("--engram-config") + 1]) == {"disk_offload": True}
    spec = json.loads(args[args.index("--speculative-config") + 1])
    assert spec["method"] == "dflash" and spec["model"] == "/models/Qwen4-35B-A3B-Dflash2"
    gen_cfg = json.loads(args[args.index("--override-generation-config") + 1])
    assert gen_cfg == {"min_p": 0.05, "presence_penalty": 0.2}
    assert any(a.endswith("Qwen4-35B-A3B-uncensored-NVFP4:/models/Qwen4-35B-A3B-uncensored-NVFP4:ro") for a in args)
    assert subprocess.run(["bash", str(launcher)], capture_output=True).returncode != 0
print("Qwen4 NVFP4 DFlash2 launcher argument checks passed")
