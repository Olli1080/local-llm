import re
import sys
import json
import time
import shutil
import tempfile
import argparse
import urllib.request
import zipfile
import subprocess
from pathlib import Path

# --- Configuration ---
# llama-server downloads the model itself on first start (-hf), into the Hugging Face cache.
HF_MODEL = "unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS"

# Oldest llama.cpp build known to load the Qwen4 architecture ("qwen4exp").
MIN_LLAMA_BUILD = 12973
CUDA_VERSION = "13.5"

BASE_DIR = Path.home() / "QwenTurboQuant_CPP"
BIN_DIR = BASE_DIR / "bin"
OPENCODE_CONFIG_DIR = Path.home() / ".config" / "opencode"

def print_status(msg):
    print(f"\n[+] {msg}")

def get_latest_llama_urls():
    """Returns the download URLs of the newest llama.cpp Windows x64 CUDA build and its DLLs.

    The nightly builds are marked as pre-releases, so /releases/latest does not list them.
    """
    print("    -> Querying GitHub API for the newest llama.cpp build...")
    api_url = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10"
    suffix = f"-bin-win-cuda-{CUDA_VERSION}-x64.zip"

    try:
        req = urllib.request.Request(api_url, headers={'User-Agent': 'Python-urllib'})
        with urllib.request.urlopen(req) as response:
            releases = json.loads(response.read().decode())
    except Exception as e:
        print(f"    -> API Error: {e} (If this is a 403, you hit the GitHub rate limit. Wait an hour.)")
        return []

    for release in releases:
        assets = {a["name"]: a["browser_download_url"] for a in release.get("assets", [])}
        llama_name = f"llama-{release['tag_name']}{suffix}"
        cudart_name = f"cudart-llama{suffix}"
        if llama_name in assets and cudart_name in assets:
            return [assets[llama_name], assets[cudart_name]]
    return []

def download_file(url, dest_path):
    """Streams url to dest_path. A partial download never ends up under the final name."""
    if dest_path.exists():
        print(f"    -> {dest_path.name} already exists. Skipping download.")
        return True
    print(f"    -> Downloading {dest_path.name}... (This might take a while)")
    part_path = dest_path.with_name(dest_path.name + ".part")
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'Python-urllib'})
        with urllib.request.urlopen(req) as response, open(part_path, 'wb') as out_file:
            shutil.copyfileobj(response, out_file, length=1024 * 1024)
        part_path.replace(dest_path)
        print("    -> Download complete!")
        return True
    except Exception as e:
        print(f"    -> Error downloading file: {e}")
        return False

def setup_directories():
    print_status("Creating directory structure...")
    BIN_DIR.mkdir(parents=True, exist_ok=True)
    OPENCODE_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    print(f"    -> Base directory: {BASE_DIR}")

def install_opencode():
    print_status("Installing OpenCode 2...")
    existing = shutil.which("opencode")
    if existing:
        result = subprocess.run([existing, "--version"], capture_output=True, text=True)
        version = re.search(r"(\d+)\.\d+\.\d+", result.stdout + result.stderr)
        if version and int(version.group(1)) >= 2:
            print("    -> OpenCode 2 is already installed. Skipping.")
        else:
            print("    -> An older or broken opencode is installed. Remove it, then run this script again:")
            print("       npm uninstall -g opencode-ai")
        return
    npm = shutil.which("npm")
    if not npm:
        print("    -> npm not found. Install Node.js, then run this script again.")
        return
    try:
        # npm blocks install scripts by default; OpenCode needs its own to place the binary.
        subprocess.check_call([npm, "install", "-g", "--allow-scripts=@opencode/cli", "@opencode/cli"])
        print("    -> OpenCode installed successfully!")
    except subprocess.CalledProcessError as e:
        print(f"    -> Failed to install OpenCode: {e}")

def find_llama_server():
    return next(BIN_DIR.rglob("llama-server.exe"), None)

def get_llama_build(exe_path):
    """Returns the build number of a llama-server binary, or 0 if it cannot be determined."""
    try:
        result = subprocess.run([str(exe_path), "--version"], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return 0
    output = result.stdout + result.stderr
    # Newer builds print "(build 12973, ...)", older ones "version: 10233 (...)".
    match = re.search(r"\bbuild (\d+)", output) or re.search(r"version: (\d+) \(", output)
    return int(match.group(1)) if match else 0

def download_and_extract_llama():
    print_status("Setting up llama.cpp server...")

    existing_exe = find_llama_server()
    old_build = get_llama_build(existing_exe) if existing_exe else 0
    if old_build >= MIN_LLAMA_BUILD:
        print(f"    -> llama-server build {old_build} is new enough. Skipping download.")
        return True

    urls = get_latest_llama_urls()
    if not urls:
        print("    -> Could not find a valid llama.cpp release URL. Please download manually from https://github.com/ggml-org/llama.cpp/releases")
        return False

    # Extract next to the current install and swap only once everything is there.
    staging_dir = Path(tempfile.mkdtemp(prefix="bin_new_", dir=BASE_DIR))
    for url in urls:
        zip_path = BASE_DIR / url.split('/')[-1]
        # The cudart archive has the same name in every release, so never reuse an old one.
        zip_path.unlink(missing_ok=True)
        if not download_file(url, zip_path):
            return False
        print(f"    -> Extracting {zip_path.name}...")
        try:
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(staging_dir)
            zip_path.unlink()
        except Exception as e:
            print(f"    -> Error extracting zip file: {e}")
            return False

    try:
        if any(BIN_DIR.iterdir()):
            backup_dir = BASE_DIR / f"bin_b{old_build}_{time.strftime('%Y%m%d-%H%M%S')}"
            BIN_DIR.rename(backup_dir)
            print(f"    -> Previous install kept at {backup_dir}")
        else:
            BIN_DIR.rmdir()
        staging_dir.rename(BIN_DIR)
    except OSError as e:
        print(f"    -> Could not replace {BIN_DIR} (is llama-server still running?): {e}")
        return False
    return True

def deep_merge(source, destination):
    """Recursively merges source dict into destination dict."""
    for key, value in source.items():
        if isinstance(value, dict):
            node = destination.setdefault(key, {})
            deep_merge(value, node)
        else:
            destination[key] = value
    return destination

def drop_v1_settings(config):
    """Removes OpenCode 1 keys that config.json replaces with their OpenCode 2 names."""
    config.pop("permission", None)
    providers = config.get("provider", {})
    providers.pop("local", None)
    if not providers:
        config.pop("provider", None)

def configure_opencode():
    print_status("Configuring OpenCode AI...")
    # OpenCode 2 reads opencode.json only.
    config_path = OPENCODE_CONFIG_DIR / "opencode.json"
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
            drop_v1_settings(existing_config)
            # Merge new data into existing config
            config_data = deep_merge(new_config_data, existing_config)
            print("    -> Merged with existing configuration.")
        except Exception as e:
            print(f"    -> Could not parse existing config, using new: {e}")

    if config_path.exists():
        backup_file(config_path)
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config_data, f, indent=2)
    print(f"    -> Config written to {config_path}")

def backup_file(path):
    backup_path = path.with_name(f"{path.name}.bak-{time.strftime('%Y%m%d-%H%M%S')}")
    shutil.copy2(path, backup_path)
    print(f"    -> Backup written to {backup_path}")

def create_launcher():
    print_status("Creating launch script (start_server.bat)...")
    launcher_path = BASE_DIR / "start_server.bat"
    template_path = Path(__file__).parent / "start_server.bat.template"
    
    if not template_path.exists():
        print(f"    -> ERROR: {template_path} not found!")
        return

    llama_exe_path = find_llama_server()
    if not llama_exe_path:
        print("    -> ERROR: Could not find llama-server.exe after extraction!")
        return

    with open(template_path, "r", encoding="utf-8") as f:
        template_content = f.read()

    # Keep a host the user has set by hand in the existing launcher (e.g. 0.0.0.0 for LAN access).
    host = "127.0.0.1"
    old_content = launcher_path.read_text(encoding="utf-8") if launcher_path.exists() else None
    if old_content:
        match = re.search(r"--host\s+([^\s^]+)", old_content)
        if match:
            host = match.group(1)

    # Inject values into template
    bat_content = template_content.replace("{{EXE_DIR}}", str(llama_exe_path.parent))
    bat_content = bat_content.replace("{{EXE_NAME}}", llama_exe_path.name)
    bat_content = bat_content.replace("{{HF_MODEL}}", HF_MODEL)
    bat_content = bat_content.replace("{{HOST}}", host)

    if old_content is not None and old_content != bat_content:
        backup_file(launcher_path)
    with open(launcher_path, "w", encoding="utf-8") as f:
        f.write(bat_content)
    print(f"    -> Launcher created at {launcher_path} (host {host})")

def main():
    parser = argparse.ArgumentParser(description="Set up Qwen4-35B-A3B with llama.cpp and OpenCode.")
    parser.add_argument("--configure-opencode", action="store_true",
                        help="merge config.json into the global OpenCode config")
    args = parser.parse_args()

    print("Initializing Qwen4-35B-A3B + llama.cpp + OpenCode AI setup script...")
    setup_directories()
    install_opencode()

    if not download_and_extract_llama():
        sys.exit(1)

    if args.configure_opencode:
        configure_opencode()
    create_launcher()

    print_status("Setup Complete!")
    print("-" * 60)
    print("IMPORTANT NEXT STEPS:")
    print(f"1. Run {BASE_DIR}\\start_server.bat to boot the local AI model.")
    print("   The first start downloads the model (~32 GB).")
    print("2. Open a new terminal and type 'opencode' to start coding.")
    print("-" * 60)

if __name__ == "__main__":
    main()