
import time, subprocess, requests, os
from IPython.display import clear_output

HOST = "http://127.0.0.1:8000"
INTERVAL = 2
LOG = "/tmp/llama.log"

def sh(cmd):
    return subprocess.run(
        cmd, shell=True, capture_output=True, text=True
    ).stdout.strip()

def get_json(url):
    return requests.get(url, timeout=3).json()

try:
    while True:
        lines = [time.strftime("%H:%M:%S"), ""]

        # llama.cpp server
        if "server_process" in globals() and server_process.poll() is None:
            lines.append("llama.cpp: UP")
            try:
                data = get_json(f"{HOST}/v1/models")
                for m in data.get("data", []):
                    lines.append(f"  Model: {m.get('id', 'unknown')}")
                    lines.append(f"  Object: {m.get('object', '?')}")
            except requests.RequestException:
                lines.append("  API: NOT RESPONDING")
        else:
            lines.append("llama.cpp: DOWN")

        # Model configuration
        lines.append("")
        lines.append(f"  Context: {globals().get('N_CTX', '?')}")
        lines.append(f"  GPU layers: {globals().get('N_GPU_LAYERS', '?')}")
        lines.append(f"  Batch size: {globals().get('N_BATCH', '?')}")
        lines.append(f"  Repository: {globals().get('MODEL_REPO', '?')}")

        # Server log
        lines.append("")
        lines.append("Server log:")
        lines.append(sh(f"tail -4 {LOG} 2>/dev/null") or "  No logs")

        # ngrok tunnel
        try:
            tunnels = get_json(
                "http://127.0.0.1:4040/api/tunnels"
            ).get("tunnels", [])

            lines.append("")
            lines.append(
                "Tunnel: " +
                (tunnels[0]["public_url"] if tunnels else "NO TUNNEL")
            )
        except requests.RequestException:
            lines.append("")
            lines.append("Tunnel: DOWN")

        # GPU memory and utilization
        gpus = sh(
            "nvidia-smi --query-gpu=index,name,memory.used,memory.total,"
            "utilization.gpu,temperature.gpu "
            "--format=csv,noheader,nounits"
        )

        lines.append("")
        lines.append("GPU STATUS:")

        for g in gpus.splitlines():
            values = [x.strip() for x in g.split(",")]
            if len(values) == 6:
                i, name, used, total, util, temp = values
                lines.append(
                    f"GPU{i} {name}: {used}/{total} MiB | "
                    f"Util {util}% | {temp}°C"
                )

        # CPU and RAM
        ram = sh("free -m | awk '/Mem:/ {print $3 \"/\" $2 \" MB\"}'")
        cpu = sh("top -bn1 | grep 'Cpu(s)' | head -1")

        lines.append("")
        lines.append(f"RAM: {ram}")
        lines.append(f"CPU: {cpu}")

        clear_output(wait=True)
        print("\n".join(lines))
        time.sleep(INTERVAL)

except KeyboardInterrupt:
    print("Monitor stopped.")
