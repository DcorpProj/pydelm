print("Loading Transformers...")
from transformers import pipeline, AutoTokenizer
print("Loading PyTorch...")
from torch import device as torch_device
from torch.cuda import is_available as is_cuda
from torch import float16 as fp16
print("Loading Rich...")
from rich.markdown import Markdown
from rich.console import Console
print("Almost ready!")
import argparse
from huggingface_hub import HfApi
parser = argparse.ArgumentParser(prog="Pydelm 1.3", description="Rewritten original Pydelm.")
parser.add_argument("model", help="Name of model to load")
args = parser.parse_args()
device = torch_device("cuda") if is_cuda() else torch_device("cpu")
if args.model.startswith("model="):
    args.model = args.model.split("=", maxsplit=2)[1]
if not args.model:
    print("[ERROR] Specify model name.")
c = Console()
api = HfApi()
if not api.repo_exists(args.model):
    print(f"[ERROR] Model {args.model} not found")
    exit(1)
tokenizer = AutoTokenizer.from_pretrained(args.model)
model = pipeline("text-generation", model=args.model, tokenizer=tokenizer, device=device, torch_dtype=fp16)
print("[INFO] Model loaded.")
print("[TIP] !exit to exit program, !messages to see messages and !clear for clear chat.")
def generate(prompt, messages):
    formatted_text = tokenizer.apply_chat_template(messages + [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    generated = model(formatted_text, top_p=0.5, temperature=0.7, num_return_sequences=1, max_new_tokens=768, truncation=True, min_length=None)[0]['generated_text']
    if not generated.strip():
        return "[Empty response]"
    if generated.startswith(formatted_text):
        return generated[len(formatted_text):].strip()
    return generated
messages = []
while True:
    try:
        prompt = c.input("[bold blue] >>> ")
        if prompt == "!exit":
            exit(0)
        elif prompt == "!clear":
            messages.clear()
            c.print("[bold green]History cleaned.")
            continue
        elif prompt == "!messages":
            for i in messages:
                if i['role'] == 'assistant':
                    c.print("Assistant:")
                    c.print(Markdown(i['content']))
                    print()
                elif i['role'] == 'user':
                    c.print("You:")
                    c.print(i['content'])
                    print()
            continue
        elif prompt.startswith("!"):
            c.print("[bold red] [PYDELM] unknown command")
            continue
        if not prompt.strip():
            c.print("[bold blue] [PYDELM] empty prompt")
            continue
        messages.append({"role": "user", "content": prompt})
        c.print(f"[blue]{args.model}[/]:")
        text = generate(prompt, messages)
        c.print(Markdown(text))
        messages.append({"role": "assistant", "content": text})
        if len(messages) > 30:
            c.print(f"[bold red]*** cleaning chat ({len(messages)} > 30) ***")
            messages = messages[-30:]
    except KeyboardInterrupt:
        c.print("\n\n[bold red]Interrupted by user.")
        exit(0)