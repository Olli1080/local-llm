# Qwen-Code-Next

A streamlined setup for running Qwen4-35B-A3B locally using `llama.cpp` and integrating it with `OpenCode` 2.

## Features

- **Automated Setup:** Downloads the newest `llama.cpp` Windows CUDA build and replaces an install that is too old for Qwen4.
- **OpenCode AI Integration:** Can configure OpenCode AI to use the local model (`--configure-opencode`).
- **Smart Configuration:** Merges project settings with your existing OpenCode configuration to preserve your preferences.
- **Templated Launcher:** Generates a custom `start_server.bat` optimized for your local environment.

## Prerequisites

- Windows with an NVIDIA GPU with 24 GB VRAM and a driver that supports CUDA 13.
- About 35 GB of free disk space.
- Python 3.8+ installed and in your PATH.
- Node.js with `npm`, for installing OpenCode.

## Quick Start

1. **Run the Setup:**
   ```powershell
   python setup.py
   ```
   This will:
   - Create a workspace at `%USERPROFILE%\QwenTurboQuant_CPP`.
   - Download the `llama.cpp` server (an older install is kept as `bin_b<build>_<date>`).
   - Install OpenCode 2 (`@opencode/cli`) if `opencode` is not on the PATH.
   - Generate `start_server.bat` (an existing one is backed up, its `--host` value is kept).

   To also merge `config.json` into your global OpenCode config:
   ```powershell
   python setup.py --configure-opencode
   ```

2. **Start the Model:**
   Run the generated script. The first start downloads the model (~32 GB) into the Hugging Face cache:
   ```powershell
   %USERPROFILE%\QwenTurboQuant_CPP\start_server.bat
   ```

3. **Start Coding:**
   Open a new terminal and run:
   ```powershell
   opencode
   ```

## Project Structure

- `setup.py`: The main installation and configuration script.
- `config.json`: Project-specific configuration for OpenCode AI.
- `start_server.bat.template`: A template for the local server launch script.
- `start_server.bat`: (Local only) Reference for server parameters.

## Configuration Details

The setup script performs a **deep merge** of the local `config.json` into your global OpenCode config (`~/.config/opencode/opencode.json`). This ensures that the `local` provider and the `qwen4-35b-a3b` model are added. Your other providers stay; settings that `config.json` also defines (the default `model`, `permissions` and the `local` provider) are overwritten, with a backup of the previous file.

## Model Settings

- **Quant:** `UD-IQ4_XS` from `unsloth/Qwen4-35B-A3B-GGUF`, chosen to fit on a 24 GB card.
- **N-gram table (Engram):** read from disk on demand (`--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU`), so it takes no VRAM.
- **Vision:** switched off (`--no-mmproj`) to save VRAM.
