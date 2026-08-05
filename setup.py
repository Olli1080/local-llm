import os
import sys
import json
import urllib.request
import zipfile
import subprocess
from pathlib import Path

# --- Configuration ---
# Note: Ensure this URL points to the actual repository where your Qwen3.6-27B GGUF is hosted.
MODEL_URL = "https://huggingface.co/unsloth/Qwen3.6-27B-MTP-GGUF/resolve/main/Qwen3.6-27B-UD-Q4_K_XL.gguf"
MODEL_FILENAME = "Qwen3.6-27B-UD-Q4_K_XL.gguf"

BASE_DIR = Path.home() / "QwenTurboQuant_CPP"
MODEL_DIR = BASE_DIR / "models"
BIN_DIR = BASE_DIR / "bin"
OPENCODE_CONFIG_DIR = Path.home() / ".config" / "opencode"

def print_status(msg):
    print(f"\n[+] {msg}")

def get_latest_llama_urls():
    """Dynamically fetches the latest official llama.cpp Windows CUDA build and DLL URLs."""
    print("    -> Querying GitHub API for the latest llama.cpp release...")
    api_url = "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest"
    
    llama_url = None
    cudart_url = None
    
    try:
        req = urllib.request.Request(api_url, headers={'User-Agent': 'Python-urllib'})
        with urllib.request.urlopen(req) as response:
            release_info = json.loads(response.read().decode())
            for asset in release_info.get("assets", []):
                name = asset["name"]
                
                # 1. Catch the main executable zip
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

def deep_merge(source, destination):
    """Recursively merges source dict into destination dict."""
    for key, value in source.items():
        if isinstance(value, dict):
            node = destination.setdefault(key, {})
            deep_merge(value, node)
        else:
            destination[key] = value
    return destination

def configure_opencode():
    print_status("Configuring OpenCode AI...")
    config_path = OPENCODE_CONFIG_DIR / "config.json"
    local_config_file = Path(__file__).parent / "config.json"
    
    if not local_config_file.exists():
        print(f"    -> ERROR: {local_config_file} not found!")
        return

    with open(local_config_file, "r", encoding="utf-8") as f:
        new_config_data = json.load(f)
    
    config_data = new_config_data
    if config_path.exists():
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                existing_config = json.load(f)
            # Merge new data into existing config
            config_data = deep_merge(new_config_data, existing_config)
            print("    -> Merged with existing configuration.")
        except Exception as e:
            print(f"    -> Could not parse existing config, using new: {e}")

    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config_data, f, indent=2)
    print(f"    -> Config written to {config_path}")

def create_launcher():
    print_status("Creating launch script (start_server.bat)...")
    launcher_path = BASE_DIR / "start_server.bat"
    template_path = Path(__file__).parent / "start_server.bat.template"
    
    if not template_path.exists():
        print(f"    -> ERROR: {template_path} not found!")
        return

    llama_exe_path = None
    for path in BIN_DIR.rglob("llama-server.exe"):
        llama_exe_path = path
        break
    
    if not llama_exe_path:
        print("    -> ERROR: Could not find llama-server.exe after extraction!")
        return

    with open(template_path, "r", encoding="utf-8") as f:
        template_content = f.read()

    # Inject paths into template
    bat_content = template_content.replace("{{EXE_DIR}}", str(llama_exe_path.parent))
    bat_content = bat_content.replace("{{EXE_NAME}}", llama_exe_path.name)
    bat_content = bat_content.replace("{{MODEL_PATH}}", str(MODEL_DIR / MODEL_FILENAME))

    with open(launcher_path, "w", encoding="utf-8") as f:
        f.write(bat_content)
    print(f"    -> Launcher created at {launcher_path}")

def main():
    print("🚀 Initializing Qwen3.6-27B + llama.cpp + OpenCode AI setup script...")
    setup_directories()
    install_opencode()
    
    print_status("Fetching Qwen3.6-27B Model...")
    #download_file(MODEL_URL, MODEL_DIR / MODEL_FILENAME)
    download_and_extract_llama()
    
    #configure_opencode()
    #create_launcher()
    
    print_status("Setup Complete!")
    print("-" * 60)
    print("IMPORTANT NEXT STEPS:")
    print(f"1. Run {BASE_DIR}\\start_server.bat to boot the local AI model.")
    print("2. Open a new terminal and type 'opencode-ai' to start coding.")
    print("-" * 60)

if __name__ == "__main__":
    main()