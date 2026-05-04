# Qwen-Code-Next

A streamlined setup for running Qwen 3.6 27B locally using `llama.cpp` and integrating it with `OpenCode AI`.

## Features

- **Automated Setup:** Downloads the Qwen 3.6 27B GGUF model and the latest `llama.cpp` Windows CUDA binaries.
- **OpenCode AI Integration:** Automatically configures OpenCode AI to use the local model.
- **Smart Configuration:** Merges project settings with your existing OpenCode configuration to preserve your preferences.
- **Templated Launcher:** Generates a custom `start_server.bat` optimized for your local environment.

## Prerequisites

- Windows with a CUDA-compatible GPU.
- Python 3.8+ installed and in your PATH.
- `pip` for installing dependencies.

## Quick Start

1. **Run the Setup:**
   ```powershell
   python setup.py
   ```
   This will:
   - Create a workspace at `%USERPROFILE%\QwenTurboQuant_CPP`.
   - Download the model (~16GB) and `llama.cpp` server.
   - Install and configure `opencode-ai`.

2. **Start the Model:**
   Run the generated script:
   ```powershell
   %USERPROFILE%\QwenTurboQuant_CPP\start_server.bat
   ```

3. **Start Coding:**
   Open a new terminal and run:
   ```powershell
   opencode-ai
   ```

## Project Structure

- `setup.py`: The main installation and configuration script.
- `config.json`: Project-specific configuration for OpenCode AI.
- `start_server.bat.template`: A template for the local server launch script.
- `start_server.bat`: (Local only) Reference for server parameters.

## Configuration Details

The setup script performs a **deep merge** of the local `config.json` into your global OpenCode config (`~/.config/opencode/config.json`). This ensures that the `local` provider and the `qwen3.6-27b` model are added without overwriting your other providers or settings.
