import os, sys, re, time, shutil, subprocess, secrets, glob, requests

# ============================ CONFIG ============================

MODEL_REPO = "your-username/your-model-repo-GGUF"
MODEL_FILE = "your-model-Q5_K_M.gguf"   # for split quants, use the FIRST shard

SERVER_PORT = 8000
USE_AUTH = False
NGROK_DOMAIN = "your-subdomain.ngrok-free.dev"   # or "" for a random URL
MODEL_ALIAS = "local-coder"        # must match the model name in your client (e.g. Zed)

CTX_CANDIDATES = [98304, 65536, 49152, 32768]   # tried in order until one loads
N_GPU_LAYERS = 99
N_BATCH = 256
N_UBATCH = 256
N_THREADS = max(2, (os.cpu_count() or 4) - 2)
KV_CACHE_TYPE = "q8_0"             # "f16" = more VRAM, "q8_0" = about half
FLASH_ATTN = "on"                  # required for a quantized V cache
TENSOR_SPLIT = "11,9"              # GPU 1 also holds output/compute buffers

# Server-side sampling defaults (used whenever the client omits them)
SAMPLING = {
    "--temp": "0.6",
    "--top-p": "0.95",
    "--top-k": "20",
    "--min-p": "0.0",
    "--presence-penalty": "0.0",
    "--repeat-penalty": "1.0",
}

EXTRA_ARGS = []                    # extra raw llama-server flags
REBUILD = False                    # True forces a fresh llama.cpp build

# Kaggle Secrets: NGROK_TOKEN (required), PROXY_KEY (optional), HF_TOKEN (optional)

# ================================================================

WORKDIR = "/kaggle/working" if os.path.isdir("/kaggle/working") else "/tmp"
SRC_DIR = f"{WORKDIR}/llama.cpp"
BUILD_DIR = f"{SRC_DIR}/build"
SERVER_BIN = f"{BUILD_DIR}/bin/llama-server"
SERVER_LOG = "/tmp/llama.log"
NGROK_LOG = "/tmp/ngrok.log"
BUILD_LOG = "/tmp/llama_build.log"

def run(cmd, check=True, **kwargs):
    return subprocess.run(cmd, check=check, text=True, **kwargs)

def get_secret(name):
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret(name)
    except Exception:
        return os.environ.get(name)

def tail(path, n=5000):
    try:
        return open(path, errors="replace").read()[-n:]
    except Exception:
        return "(no log)"

def wait_for_server(url, timeout=900, headers=None, process=None):
    for _ in range(timeout):
        if process and process.poll() is not None:
            raise RuntimeError("Server exited unexpectedly:\n" + tail(SERVER_LOG))
        try:
            r = requests.get(url, timeout=5, headers=headers)
            if r.ok:
                return r.json()
        except requests.RequestException:
            pass
        time.sleep(1)
    raise RuntimeError(f"Server failed to start: {url}\n" + tail(SERVER_LOG))

def stop_process(name):
    subprocess.run(["pkill", "-f", name],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(2)

# ---------------------------------------------------------------
print("=== 1. Checking environment ===")
run(["nvidia-smi"])
gpu_result = run(["nvidia-smi", "--query-gpu=name,memory.total",
                  "--format=csv,noheader"], capture_output=True)
GPUS = [x.strip() for x in gpu_result.stdout.strip().splitlines() if x.strip()]
if not GPUS:
    raise RuntimeError("No NVIDIA GPU detected.")
print("Detected GPUs:", GPUS)

if not os.path.exists(SERVER_BIN):
    if shutil.which("nvcc") is None:
        raise RuntimeError("nvcc not found; cannot build the CUDA version of llama.cpp.")
    run(["nvcc", "--version"])

# ---------------------------------------------------------------
print("\n=== 2. Installing dependencies ===")
run([sys.executable, "-m", "pip", "install", "-q",
     "requests", "pyngrok", "huggingface-hub", "cmake", "ninja"])

# ---------------------------------------------------------------
print("\n=== 3. Building llama.cpp (CUDA, sm_75) ===")

if REBUILD and os.path.isdir(SRC_DIR):
    shutil.rmtree(SRC_DIR)

def find_cuda_driver_lib():
    real = (glob.glob("/usr/lib/x86_64-linux-gnu/libcuda.so*") +
            glob.glob("/usr/lib64/libcuda.so*") +
            glob.glob("/usr/local/nvidia/lib64/libcuda.so*"))
    stubs = (glob.glob("/usr/local/cuda*/targets/*/lib/stubs/libcuda.so") +
             glob.glob("/usr/local/cuda*/lib64/stubs/libcuda.so"))
    for c in real + stubs:
        if os.path.exists(c):
            return c
    return None

if os.path.exists(SERVER_BIN):
    print("Using existing build:", SERVER_BIN)
    os.chmod(SERVER_BIN, 0o755)      # restored files can lose the exec bit
else:
    CUDA_DRV = find_cuda_driver_lib()
    print("CUDA driver library:", CUDA_DRV)
    if not CUDA_DRV:
        run(["bash", "-c",
             "ldconfig -p | grep -i libcuda; find / -name 'libcuda.so*' 2>/dev/null | head"],
            check=False)
        raise RuntimeError("Could not find libcuda. See output above.")

    if not os.path.isdir(SRC_DIR):
        run(["git", "clone", "--depth", "1",
             "https://github.com/ggml-org/llama.cpp", SRC_DIR])
    shutil.rmtree(BUILD_DIR, ignore_errors=True)

    print("Compiling... (about 20-40 min the first time)")
    with open(BUILD_LOG, "w") as lg:
        STUB_DIR = "/tmp/cuda_driver_link"
        os.makedirs(STUB_DIR, exist_ok=True)
        link = f"{STUB_DIR}/libcuda.so"
        if os.path.lexists(link):
            os.remove(link)
        os.symlink(CUDA_DRV, link)

        r1 = subprocess.run([
            "cmake", "-S", SRC_DIR, "-B", BUILD_DIR, "-G", "Ninja",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DGGML_CUDA=ON",
            "-DGGML_CUDA_NCCL=OFF",
            "-DCMAKE_CUDA_ARCHITECTURES=75",
            f"-DCUDA_cuda_driver_LIBRARY={link}",
            f"-DCMAKE_LIBRARY_PATH={STUB_DIR}",
            "-DBUILD_SHARED_LIBS=OFF",
            "-DLLAMA_CURL=OFF",
            "-DLLAMA_BUILD_TESTS=OFF",
            "-DLLAMA_BUILD_EXAMPLES=OFF",
        ], stdout=lg, stderr=subprocess.STDOUT, text=True)
        p = subprocess.Popen(
            ["cmake", "--build", BUILD_DIR, "--target", "llama-server", "-j", "4"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        last = 0
        for line in p.stdout:
            lg.write(line)
            m = re.match(r"\[(\d+)/(\d+)\]", line)
            if m and time.time() - last > 30:
                print(f"  build progress: {m.group(1)}/{m.group(2)}", flush=True)
                last = time.time()
        p.wait()
        r2 = p
    if r1.returncode != 0 or r2.returncode != 0 or not os.path.exists(SERVER_BIN):
        raise RuntimeError("llama.cpp build failed:\n" + tail(BUILD_LOG, 6000))
    print("Build complete.")

run([SERVER_BIN, "--version"], check=False)

# ---------------------------------------------------------------
print("\n=== 4. Downloading model from Hugging Face ===")
HF_TOKEN = get_secret("HF_TOKEN")
if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN
    os.environ["HUGGING_FACE_HUB_TOKEN"] = HF_TOKEN

from huggingface_hub import list_repo_files, hf_hub_download

repo_ggufs = [f for f in list_repo_files(MODEL_REPO, token=HF_TOKEN)
              if f.lower().endswith(".gguf")]
print("GGUF files available in repo (for reference):")
for f in repo_ggufs:
    print("  ", f)

if MODEL_FILE not in repo_ggufs:
    raise RuntimeError(
        f"MODEL_FILE '{MODEL_FILE}' not found in {MODEL_REPO}.\n"
        "Copy an exact filename from the list above into MODEL_FILE.")

print("\nRepository:", MODEL_REPO)
print("GGUF:", MODEL_FILE)

shard = re.search(r"-(\d{5})-of-(\d{5})", MODEL_FILE)
if shard:
    prefix = MODEL_FILE[:shard.start()]
    parts = sorted(f for f in repo_ggufs if f.startswith(prefix) and "-of-" in f)
    paths = [hf_hub_download(MODEL_REPO, p, token=HF_TOKEN) for p in parts]
    MODEL_PATH = paths[0]
else:
    MODEL_PATH = hf_hub_download(MODEL_REPO, MODEL_FILE, token=HF_TOKEN)
print("Local path:", MODEL_PATH)

# ---------------------------------------------------------------
print("\n=== 5. Starting llama-server ===")
stop_process("llama-server")

def build_cmd(ctx):
    c = [
        SERVER_BIN,
        "--host", "0.0.0.0", "--port", str(SERVER_PORT),
        "-m", MODEL_PATH, "--alias", MODEL_ALIAS,
        "-c", str(ctx), "-ngl", str(N_GPU_LAYERS),
        "-b", str(N_BATCH), "-ub", str(N_UBATCH),
        "-t", str(N_THREADS),
        "--split-mode", "layer",
        "--flash-attn", FLASH_ATTN,
        "--cache-type-k", KV_CACHE_TYPE,
        "--cache-type-v", KV_CACHE_TYPE,
        "--jinja",                         # model's own chat template + native tool calls
    ]
    if len(GPUS) > 1:
        c += ["--tensor-split", TENSOR_SPLIT]
    for k, v in SAMPLING.items():
        c += [k, v]
    return c + EXTRA_ARGS

API_KEY = None
if USE_AUTH:
    API_KEY = get_secret("PROXY_KEY") or secrets.token_urlsafe(32)

LOCAL_URL = f"http://127.0.0.1:{SERVER_PORT}"
LOCAL_HEADERS = {"Authorization": f"Bearer {API_KEY}"} if API_KEY else {}

server_process, models, USED_CTX = None, None, None
for ctx in CTX_CANDIDATES:
    cmd = build_cmd(ctx)
    if API_KEY:
        cmd += ["--api-key", API_KEY]
    print(f"\nTrying context {ctx} ...")
    server_process = subprocess.Popen(
        cmd, env=os.environ.copy(),
        stdout=open(SERVER_LOG, "w"), stderr=subprocess.STDOUT,
        start_new_session=True)
    try:
        models = wait_for_server(f"{LOCAL_URL}/v1/models", timeout=1800,
                                 headers=LOCAL_HEADERS, process=server_process)
        USED_CTX = ctx
        break
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            print(f"  out of memory at {ctx}, trying a smaller context")
            continue
        raise

if USED_CTX is None:
    raise RuntimeError("Even the smallest context ran out of memory. "
                       "Use a smaller quant and rerun.\n" + tail(SERVER_LOG))

print(f"Model loaded with context {USED_CTX}")
print("Available models:", models)

try:
    props = requests.get(f"{LOCAL_URL}/props", headers=LOCAL_HEADERS, timeout=10).json()
    gen = props.get("default_generation_settings", {}).get("params", {})
    print("Server sampling defaults:",
          {k: gen.get(k) for k in
           ["temperature", "top_p", "top_k", "min_p",
            "presence_penalty", "repeat_penalty"]})
except Exception as e:
    print("Could not read /props:", e)

# ---------------------------------------------------------------
print("\n=== 6. Starting ngrok ===")
NGROK_TOKEN = get_secret("NGROK_TOKEN")
if not NGROK_TOKEN:
    raise RuntimeError("NGROK_TOKEN missing from Kaggle Secrets.")

from pyngrok import ngrok, conf

pcfg = conf.get_default()
ngrok.install_ngrok(pcfg)
NGROK_BIN = pcfg.ngrok_path

stop_process("ngrok")
run([NGROK_BIN, "config", "add-authtoken", NGROK_TOKEN])

ngrok_cmd = [NGROK_BIN, "http", str(SERVER_PORT)]
if NGROK_DOMAIN:
    ngrok_cmd += ["--url", f"https://{NGROK_DOMAIN}"]

ngrok_process = subprocess.Popen(
    ngrok_cmd,
    stdout=open(NGROK_LOG, "w"),
    stderr=subprocess.STDOUT,
    start_new_session=True,
)

public_url = None
for _ in range(60):
    try:
        tunnels = requests.get("http://127.0.0.1:4040/api/tunnels",
                               timeout=3).json().get("tunnels", [])
        for t in tunnels:
            if t.get("proto") == "https":
                public_url = t["public_url"]
                break
        if public_url:
            break
    except requests.RequestException:
        pass
    time.sleep(1)

if not public_url:
    raise RuntimeError("ngrok failed:\n" + tail(NGROK_LOG, 4000))

# ---------------------------------------------------------------
print("\n=== 7. Testing public API ===")
PUBLIC_HEADERS = {"ngrok-skip-browser-warning": "true", **LOCAL_HEADERS}
remote_models = wait_for_server(f"{public_url}/v1/models", timeout=120,
                                headers=PUBLIC_HEADERS, process=server_process)
print("Remote API verified:", remote_models)

print("\n=== SETUP COMPLETE ===")
print("Model file:", MODEL_FILE)
print("Context:", USED_CTX, "| KV cache:", KV_CACHE_TYPE, "| GPUs:", GPUS)
print("API Base URL:", public_url + "/v1")
print("Model name:", MODEL_ALIAS)
print("Authentication:", "Enabled" if USE_AUTH else "Disabled")
if API_KEY:
    print("API Key:", API_KEY)
print("Required header: ngrok-skip-browser-warning: true")
print("\nKeep this Kaggle session running.")
print("Server log:", SERVER_LOG, "| ngrok log:", NGROK_LOG, "| build log:", BUILD_LOG)
print("\nTo stop: ngrok.kill(); server_process.terminate(); ngrok_process.terminate()")
