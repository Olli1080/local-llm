import os
import sys
import json
import urllib.request
import zipfile
import subprocess
from pathlib import Path

# --- Configuration ---
MODEL_URL = "https://huggingface.co/unsloth/Qwen3-Coder-Next-GGUF/resolve/main/Qwen3-Coder-Next-Q4_K_M.gguf"
MODEL_FILENAME = "Qwen3-Coder-Next-Q4_K_M.gguf"

BASE_DIR = Path.home() / "QwenTurboQuant_CPP"
MODEL_DIR = BASE_DIR / "models"
BIN_DIR = BASE_DIR / "bin"
OPENCODE_CONFIG_DIR = Path.home() / ".config" / "opencode"

def print_status(msg):
    print(f"\n[+] {msg}")

def get_latest_llama_urls():
    """Dynamically fetches the latest official llama.cpp Windows CUDA build and DLL URLs."""
    print("    -> Querying GitHub API for the latest llama.cpp release...")
    # Updated to the new official organization: ggml-org
    api_url = "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest"
    
    llama_url = None
    cudart_url = None
    
    try:
        req = urllib.request.Request(api_url, headers={'User-Agent': 'Python-urllib'})
        with urllib.request.urlopen(req) as response:
            release_info = json.loads(response.read().decode())
            for asset in release_info.get("assets", []):
                name = asset["name"]
                
                # 1. Catch the main executable zip (adapts to cuda-12.4, cuda-13.1, etc.)
                if name.startswith("llama-") and "-bin-win-cuda" in name and name.endswith(".zip"):
                    llama_url = asset["browser_download_url"]
                
                # 2. Catch the necessary CUDA runtime DLLs zip
                if name.startswith("cudart-") and "-win-cuda" in name and name.endswith(".zip"):
                    cudart_url = asset["browser_download_url"]
                    
    except Exception as e:
        print(f"    -> API Error: {e} (If this is a 403, you hit the GitHub rate limit. Wait an hour.)")
        
    return llama_url, cudart_url

def download_file(url, dest_path):
    if dest_path.exists():
        print(f"    -> {dest_path.name} already exists. Skipping download.")
        return
    print(f"    -> Downloading {dest_path.name}... (This might take a while)")
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'Python-urllib'})
        with urllib.request.urlopen(req) as response, open(dest_path, 'wb') as out_file:
            out_file.write(response.read())
        print("    -> Download complete!")
    except Exception as e:
        print(f"    -> Error downloading file: {e}")

def setup_directories():
    print_status("Creating directory structure...")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    BIN_DIR.mkdir(parents=True, exist_ok=True)
    OPENCODE_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    print(f"    -> Base directory: {BASE_DIR}")

def install_opencode():
    print_status("Installing OpenCode AI...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "opencode-ai"])
        print("    -> OpenCode AI installed successfully!")
    except subprocess.CalledProcessError as e:
        print(f"    -> Failed to install OpenCode AI: {e}")

def download_and_extract_llama():
    print_status("Setting up llama.cpp server...")
    
    existing_exe = list(BIN_DIR.rglob("llama-server.exe"))
    if existing_exe:
        print("    -> llama-server.exe already exists. Skipping download.")
        return

    llama_url, cudart_url = get_latest_llama_urls()
    
    if not llama_url:
        print("    -> Could not find a valid llama.cpp release URL. Please download manually from https://github.com/ggml-org/llama.cpp/releases")
        return

    # We need both the main exe zip AND the runtime DLL zip
    urls_to_download = [llama_url]
    if cudart_url:
        urls_to_download.append(cudart_url)
        print("    -> Found separated CUDA Runtime DLLs. Fetching both...")

    for url in urls_to_download:
        zip_name = url.split('/')[-1]
        zip_path = BASE_DIR / zip_name

        download_file(url, zip_path)

        if zip_path.exists():
            print(f"    -> Extracting {zip_path.name} to bin directory...")
            try:
                with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                    zip_ref.extractall(BIN_DIR)
                print(f"    -> Extracted {zip_name}!")
                zip_path.unlink()
            except Exception as e:
                print(f"    -> Error extracting zip file: {e}")

def configure_opencode():
    print_status("Configuring OpenCode AI...")
    config_path = OPENCODE_CONFIG_DIR / "config.json"
    
    config_data = {
      "provider": {
        "local-llama-cpp": {
          "npm": "@ai-sdk/openai-compatible",
          "options": {
            "baseURL": "http://127.0.0.1:8080/v1",
            "apiKey": "no-key-required"
          },
          "models": {
            "qwen-code-next": { "name": "Qwen3 Coder Next (80B MoE)" }
          }
        }
      },
      "model": "local-llama-cpp/qwen-code-next"
    }
    
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config_data, f, indent=2)
    print(f"    -> Config written to {config_path}")

def create_launcher():
    print_status("Creating launch script (start_server.bat)...")
    launcher_path = BASE_DIR / "start_server.bat"
    
    llama_exe_path = None
    for path in BIN_DIR.rglob("llama-server.exe"):
        llama_exe_path = path
        break
    
    if not llama_exe_path:
        print("    -> ERROR: Could not find llama-server.exe after extraction!")
        return

    exe_dir = llama_exe_path.parent
    
    bat_content = f"""@echo off
title Qwen Code Next - MoE Optimized Engine
echo Starting llama.cpp server with CPU-Pinned Experts...

cd /d "{exe_dir}"
"{llama_exe_path.name}" ^
  -m "{MODEL_DIR}\\{MODEL_FILENAME}" ^
  -ngl 99 ^
  -c 32768 ^
  -b 16384 -ub 1024 ^
  -ot "\\.([0-1][2-9]|[2-9][0-9]|[0-9][0-9][0-9])\\.ffn_(up|down|gate)_exps.=CPU" ^
  --port 8080

pause
"""
    with open(launcher_path, "w", encoding="utf-8") as f:
        f.write(bat_content)
    print(f"    -> Launcher created at {launcher_path}")

def main():
    print("🚀 Initializing Qwen3 Coder Next MoE + llama.cpp + OpenCode AI setup script...")
    setup_directories()
    install_opencode()
    
    print_status("Fetching Qwen3 Coder Next Model...")
    download_file(MODEL_URL, MODEL_DIR / MODEL_FILENAME)
    download_and_extract_llama()
    
    configure_opencode()
    create_launcher()
    
    print_status("Setup Complete!")
    print("-" * 60)
    print("IMPORTANT NEXT STEPS:")
    print(f"1. Run {BASE_DIR}\\start_server.bat to boot the local AI model.")
    print("2. Open a new terminal and type 'opencode-ai' to start coding.")
    print("-" * 60)

if __name__ == "__main__":
    main()