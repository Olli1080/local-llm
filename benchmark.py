import time
import requests
import json

# ==========================================
# CONFIGURATION
# ==========================================
LLAMA_SERVER_URL = "http://127.0.0.1:8085/v1/chat/completions"

# Context target parameters (Approx 4 chars per token)
TARGET_TOKENS = 120_000 - 2_000
CHARS_PER_TOKEN = 7.4
TARGET_CHAR_COUNT = int(TARGET_TOKENS * CHARS_PER_TOKEN)

# Test settings
NEEDLE_DEPTH_PCT = 75  # 50 = middle, 75 = 3/4 through, 90 = near the end
SECRET_PASSKEY = "9482-ZETA-DELTA"
NEEDLE_TEXT = f"\n\n[CONFIDENTIAL MEMORANDUM]: The maintenance access vault passkey is strictly set to {SECRET_PASSKEY}.\n\n"
QUESTION = "What is the maintenance access vault passkey? State only the passkey."

# Base background text (repeated to build non-repetitive filler blocks)
FILLER_BLOCK = (
    "The quarterly financial analysis indicates steady operational growth across all primary infrastructure sectors. "
    "Logistics optimization routines have successfully mitigated supply chain friction by 14% over baseline projections. "
    "System hardware performance metrics remain well within normal operational parameters. Continuous monitoring of temperature "
    "and voltage regulation ensures uninterrupted deployment cycles across compute nodes. Software dependencies are maintained "
    "according to scheduled lifecycle versioning standards to maintain long-term stability and security compliance. "
)

# ==========================================
# PROMPT GENERATION
# ==========================================
def generate_haystack(target_chars, needle, depth_pct):
    print(f"Generating ~{TARGET_TOKENS:,} token haystack ({target_chars:,} characters)...")
    
    # Calculate character lengths
    needle_len = len(needle)
    available_chars = target_chars - needle_len
    
    split_point = int(available_chars * (depth_pct / 100.0))
    
    # Build text leading up to the needle
    prefix_blocks = (split_point // len(FILLER_BLOCK)) + 1
    prefix_text = (FILLER_BLOCK * prefix_blocks)[:split_point]
    
    # Build remaining text after needle
    suffix_needed = available_chars - len(prefix_text)
    suffix_blocks = (suffix_needed // len(FILLER_BLOCK)) + 1
    suffix_text = (FILLER_BLOCK * suffix_blocks)[:suffix_needed]
    
    # Assemble full context
    full_context = prefix_text + needle + suffix_text
    print(f"Haystack built! Inserted needle at {depth_pct}% depth (~char position {len(prefix_text):,}).")
    return full_context

# ==========================================
# EXECUTE TEST
# ==========================================
def run_niah_test():
    context = generate_haystack(TARGET_CHAR_COUNT, NEEDLE_TEXT, NEEDLE_DEPTH_PCT)
    
    prompt_payload = {
        "model": "qwen4-35b-a3b",
        "messages": [
            {
                "role": "system",
                "content": "You are a precise retrieval assistant. Output ONLY the requested answer without any reasoning steps or thinking process."
            },
            {
                "role": "user",
                "content": f"Context Document:\n{context}\n\nTask:\n{QUESTION}"
            }
        ],
        "temperature": 0.1,  # Slight relaxation prevents MTP speculative lockup
        "max_tokens": 2000,
        "stream": False
    }

    print("\n" + "="*50)
    print(f"Sending request to llama-server at {LLAMA_SERVER_URL}")
    print("Ingesting prompt... (Prefill time will take several seconds for 120k context)")
    print("="*50 + "\n")

    start_time = time.time()
    
    try:
        response = requests.post(
            LLAMA_SERVER_URL,
            headers={"Content-Type": "application/json"},
            data=json.dumps(prompt_payload),
            timeout=600  # 10 minute timeout for large prefill
        )
        
        elapsed_time = time.time() - start_time
        
        if response.status_code == 200:
            result = response.json()
            message = result['choices'][0]['message']
            answer = message.get('content', '').strip()
            
            # If standard content is empty, check reasoning_content field
            if not answer and 'reasoning_content' in message:
                answer = message['reasoning_content'].strip()
            usage = result.get('usage', {})
            
            prompt_tokens = usage.get('prompt_tokens', 'N/A')
            completion_tokens = usage.get('completion_tokens', 'N/A')
            
            print("--- RESULTS ---")
            print(f"Total Processing Time: {elapsed_time:.2f} seconds")
            print(f"Prompt Tokens Evaluated: {prompt_tokens}")
            print(f"Output Tokens: {completion_tokens}")
            print("-" * 35)
            print(f"Model Output: \"{answer}\"")
            print("-" * 35)
            
            # Accuracy evaluation
            if SECRET_PASSKEY in answer:
                print("PASSED: Needle accurately retrieved at 120k context!")
            else:
                print("FAILED: Model missed the needle or hallucinated.")
                print(f"Expected to find: {SECRET_PASSKEY}")
                
        else:
            print(f"Server returned status code {response.status_code}: {response.text}")
            
    except requests.exceptions.Timeout:
        print("ERROR: Request timed out. llama-server took longer than 600s.")
    except Exception as e:
        print(f"ERROR: Failed to communicate with llama-server: {e}")

if __name__ == "__main__":
    run_niah_test()