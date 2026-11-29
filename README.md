# Kaggle llama.cpp Server

A Kaggle notebook setup for building and running a CUDA-enabled llama.cpp server, exposing an OpenAI-compatible API through ngrok.

The project downloads a GGUF model from Hugging Face, compiles `llama-server`, attempts increasingly conservative context sizes, starts an ngrok tunnel, and verifies the public API endpoint. It also includes a live terminal-style monitor for server, model, tunnel, GPU, CPU, and memory status.

## Features

- Builds llama.cpp with CUDA support in the Kaggle environment
- Downloads single-file or multi-shard GGUF models from Hugging Face
- Uses a configurable quantized KV cache and flash attention
- Supports one or multiple NVIDIA GPUs
- Automatically retries model loading with smaller context sizes
- Exposes the server through ngrok
- Supports optional bearer-token authentication
- Provides OpenAI-compatible `/v1/chat/completions`, `/v1/completions`, and `/v1/models` endpoints
- Includes a live status monitor

## Repository Contents

| File | Purpose |
| --- | --- |
| `main.py` | Installs dependencies, builds llama.cpp, downloads the model, starts the server, creates the ngrok tunnel, and verifies the public API. |
| `monitor.py` | Displays live llama.cpp, ngrok, GPU, CPU, RAM, model, and server-log status. |
| `README.md` | Setup and usage documentation. |

## Requirements

The recommended environment is a Kaggle notebook with:

- A NVIDIA GPU accelerator
- Internet access
- An ngrok account and auth token
- A Hugging Face model repository containing one or more GGUF files
- Optional Kaggle secrets for private resources or API authentication

The default build targets CUDA compute capability `sm_75`. Run it only on a compatible or more recent NVIDIA accelerator. Kaggle GPU availability and type can change between sessions.

## Quick Start

1. Create a Kaggle notebook and enable a GPU accelerator.
2. Upload or clone this repository into the notebook environment.
3. Open `main.py` and update the configuration values at the top.
4. Add the required Kaggle secrets.
5. Run `main.py`.
6. Keep the notebook session active.
7. Use the printed public API base URL and model name in an OpenAI-compatible client.

### Kaggle Secrets

Add secrets through Kaggle's notebook secret manager:

| Secret | Required | Purpose |
| --- | --- | --- |
| `NGROK_TOKEN` | Yes | Authenticates the ngrok tunnel. |
| `HF_TOKEN` | For gated or private Hugging Face repositories | Downloads private or access-controlled model files. |
| `PROXY_KEY` | Only when `USE_AUTH = True` | Sets the bearer token for the llama.cpp API. |

If `USE_AUTH` is enabled and `PROXY_KEY` is not configured, the script generates a random API key for the current session.

The script uses Kaggle secrets when the notebook secret API is available. It otherwise falls back to environment variables with the same names.

## Configuration

All primary settings are in the `CONFIG` section of `main.py`.

### Model Settings

```python
MODEL_REPO = "your-username/your-model-repo-GGUF"
MODEL_FILE = "your-model-Q5_K_M.gguf"
MODEL_ALIAS = "local-coder"
```

- `MODEL_REPO`: Hugging Face repository ID, for example `organization/model-GGUF`.
- `MODEL_FILE`: Exact GGUF filename. The script lists available GGUF files before validation.
- `MODEL_ALIAS`: Name returned by the API and used by clients.

For split GGUF models, set `MODEL_FILE` to the first shard, such as `model-00001-of-00002.gguf`. The script detects the shard pattern, downloads all matching shards, and passes the first shard as the model path.

### Server Settings

```python
SERVER_PORT = 8000
USE_AUTH = False
NGROK_DOMAIN = "your-subdomain.ngrok-free.dev"
```

- `SERVER_PORT`: Port on which llama.cpp listens inside Kaggle.
- `USE_AUTH`: Enables llama.cpp API-key authentication.
- `NGROK_DOMAIN`: Reserved ngrok domain. Leave it as an empty string for a random URL.

When authentication is enabled, clients must send:

```text
Authorization: Bearer <API_KEY>
```

### Context and GPU Settings

```python
CTX_CANDIDATES = [98304, 65536, 49152, 32768]
N_GPU_LAYERS = 99
N_BATCH = 256
N_UBATCH = 256
N_THREADS = max(2, (os.cpu_count() or 4) - 2)
```

The script tries each context size in order. It retries only when server startup reports an out-of-memory condition. The first context that starts successfully is used for the session.

- `N_GPU_LAYERS`: Number of model layers to offload to GPU. Use `99` to offload as many as supported.
- `N_BATCH`: Prompt batch size.
- `N_UBATCH`: Physical batch size used during evaluation.
- `N_THREADS`: CPU thread count.

For systems with more than one GPU, `TENSOR_SPLIT = "11,9"` distributes model tensors across GPUs. Adjust the ratio for the GPUs in the Kaggle session.

### KV Cache and Attention

```python
KV_CACHE_TYPE = "q8_0"
FLASH_ATTN = "on"
```

`KV_CACHE_TYPE` can be changed to `f16` for higher precision or `q8_0` to reduce KV-cache memory usage. Flash attention is enabled by default because it is required for a quantized V cache in this configuration.

### Sampling Defaults

```python
SAMPLING = {
    "--temp": "0.6",
    "--top-p": "0.95",
    "--top-k": "20",
    "--min-p": "0.0",
    "--presence-penalty": "0.0",
    "--repeat-penalty": "1.0",
}
```

These values are used when a client does not provide its own sampling options.

Additional llama-server flags can be appended through:

```python
EXTRA_ARGS = []
```

Set `REBUILD = True` to delete the existing llama.cpp source directory and perform a clean build.

## Build Behavior

At startup, `main.py` performs the following steps:

1. Checks NVIDIA GPU availability.
2. Locates a CUDA driver library and validates the compiler.
3. Installs Python dependencies.
4. Clones llama.cpp or reuses an existing build.
5. Builds `llama-server` with CUDA support and the fixed `sm_75` architecture target.
6. Downloads the configured GGUF model and any split shards.
7. Tries the configured context sizes until the model fits.
8. Starts llama.cpp on port `8000`.
9. Configures ngrok and returns a public HTTPS URL.
10. Verifies `/v1/models` through the public tunnel.

Build output is written to `/tmp/llama_build.log`. The first build can take approximately 20 to 40 minutes. Existing builds are reused until `REBUILD` is enabled or the build directory is removed.

## API Usage

After startup, the script prints an API base URL similar to:

```text
https://example.ngrok-free.dev/v1
```

An OpenAI-compatible client should use that URL, set the model name to `MODEL_ALIAS`, and include the ngrok browser-warning header:

```text
ngrok-skip-browser-warning: true
```

### Chat Completion Example

```bash
curl https://example.ngrok-free.dev/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "ngrok-skip-browser-warning: true" \
  -H "Authorization: Bearer <API_KEY>" \
  -d '{
    "model": "local-coder",
    "messages": [
      {"role": "system", "content": "You are a helpful coding assistant."},
      {"role": "user", "content": "Write a Python function that reverses a string."}
    ],
    "temperature": 0.6
  }'
```

The `Authorization` header is only required when `USE_AUTH = True`.

### Model Discovery

```bash
curl https://example.ngrok-free.dev/v1/models \
  -H "ngrok-skip-browser-warning: true"
```

### Python Client Example

```python
import openai

client = openai.OpenAI(
    base_url="https://example.ngrok-free.dev/v1",
    api_key="<API_KEY_OR_ANY_NONEMPTY_STRING>",
    default_headers={"ngrok-skip-browser-warning": "true"},
)

response = client.chat.completions.create(
    model="local-coder",
    messages=[{"role": "user", "content": "Explain GPUs briefly."}],
)

print(response.choices[0].message.content)
```

When authentication is disabled, the OpenAI client still requires a non-empty API key value, but the server does not validate it.

## Client Configuration

The server can be used with OpenAI-compatible desktop and editor clients. Configure:

| Setting | Value |
| --- | --- |
| API base URL | Printed ngrok URL with `/v1` |
| API model | Value of `MODEL_ALIAS` |
| API key | Generated or configured key, or a placeholder when authentication is disabled |
| Custom header | `ngrok-skip-browser-warning: true` |

llama.cpp is started with `--jinja`, enabling model chat templates and native tool calls where supported by the selected model.

## Live Monitoring

Run `monitor.py` in a separate Kaggle cell after `main.py` has started. The monitor refreshes every two seconds and reports:

- llama.cpp process and API status
- Loaded model ID and object type
- Active context, GPU-layer, batch, and repository settings
- Last server log entries
- ngrok public tunnel status
- NVIDIA GPU memory, utilization, and temperature
- RAM and CPU usage

Stop the monitor with `Ctrl+C`.

## Logs

| Log | Location |
| --- | --- |
| llama.cpp server | `/tmp/llama.log` |
| ngrok | `/tmp/ngrok.log` |
| llama.cpp build | `/tmp/llama_build.log` |

To inspect a log from a Kaggle cell:

```python
print(open("/tmp/llama.log", errors="replace").read())
```

## Stopping the Services

Run the following from the same notebook process:

```python
ngrok.kill()
server_process.terminate()
ngrok_process.terminate()
```

Stopping the Kaggle session also terminates both processes.

## Troubleshooting

### No NVIDIA GPU detected

- Enable a GPU accelerator for the notebook.
- Reconnect or restart the notebook session.
- Run `nvidia-smi` to verify GPU visibility.

### `nvcc` or CUDA driver library not found

- Confirm that the notebook is using a CUDA-enabled GPU environment.
- Restart the runtime and rerun `main.py`.
- Set `REBUILD = True` if a partial build left stale files.

### Model file not found

Check the exact case-sensitive filename reported in the Hugging Face repository list. Update `MODEL_REPO` and `MODEL_FILE` with matching values.

### Model loads but later runs out of memory

Try in order:

- A smaller quant, such as Q4 instead of Q5 or Q8.
- Lower context sizes in `CTX_CANDIDATES`.
- A smaller `N_BATCH` or `N_UBATCH`.
- A lower KV-cache precision.
- Fewer GPU layers, if the model must fit in mixed CPU/GPU memory.

### ngrok token or tunnel failure

- Confirm that `NGROK_TOKEN` is set correctly in Kaggle secrets.
- Verify that the reserved domain in `NGROK_DOMAIN` belongs to the ngrok account.
- Leave `NGROK_DOMAIN` empty to test with a random URL.
- Inspect `/tmp/ngrok.log`.

The required secret name is `NGROK_TOKEN`.

### Public API is unreachable

- Confirm that the llama.cpp process is still running.
- Check `/tmp/llama.log` for startup or runtime errors.
- Add `ngrok-skip-browser-warning: true` to client requests.
- If authentication is enabled, verify the bearer token and restart the process if it changed.

### Build takes too long or fails

The first build is the slowest. Inspect `/tmp/llama_build.log` for compiler errors. If the source or build cache is incomplete, set `REBUILD = True` and rerun.

## Security Considerations

- An active ngrok endpoint is publicly reachable until it is stopped or the session ends.
- Keep `USE_AUTH = True` and configure `PROXY_KEY` for a persistent bearer token.
- Do not put production credentials or sensitive files in public model prompts or logs.
- Revoke or rotate ngrok or Hugging Face credentials if a Kaggle session is shared unexpectedly.
- Restrict model and repository access where possible.

## Limitations

- Kaggle sessions are temporary and may disconnect or expire.
- Downloaded models and compiled binaries are not guaranteed to survive runtime restarts.
- The fixed CUDA architecture is `sm_75`; other accelerator architectures are not configured explicitly.
- GPU hardware and VRAM availability vary between Kaggle sessions.
- Reserved ngrok domains require a compatible ngrok plan and account.
- Public URLs and API keys can change after restart.

## License

No repository license is currently declared. Confirm the licenses for llama.cpp and the selected GGUF model before redistribution or commercial use.
