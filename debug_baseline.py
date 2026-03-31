import sys, os, json
sys.path.insert(0, '.')

# Check which file is actually loaded
import baseline.sequential_react as sr
print('=== IMPORTED FILE ===')
print(sr.__file__)

print()
print('=== FIRST 30 LINES OF THAT FILE ===')
with open(sr.__file__) as f:
    for i, line in enumerate(f):
        print(f'{i+1:3}: {line}', end='')
        if i >= 30:
            break

print()
print('=== DOES run_sequential_react ACCEPT query_idx? ===')
import inspect
sig = inspect.signature(sr.run_sequential_react)
print(f'Signature: {sig}')

print()
print('=== DOES IT CALL target_llm OR step_llm/baseline_llm? ===')
src = inspect.getsource(sr.run_sequential_react)
if 'target_llm' in src:
    print('Uses target_llm (old version)')
elif 'step_llm' in src:
    print('Uses step_llm (new version)')
elif 'baseline_llm' in src:
    print('Uses baseline_llm (intermediate version)')
else:
    print('No LLM reference found — something is wrong')

print()
print('=== CHECKING FOR EARLY EXIT BUGS ===')
# Check if there is any condition that could exit before LLM call
if 'if not missing_lines' in src:
    print('HAS "if not missing_lines" early exit')
if 'while step_n' in src:
    print('HAS while loop')
    # Find what happens before the LLM call
    lines = src.split('\n')
    for i, line in enumerate(lines):
        if 'while step_n' in line:
            print(f'Loop starts at source line ~{i}')
            # Print next 10 lines
            for j in range(i, min(i+15, len(lines))):
                print(f'  {lines[j]}')
            break

print()
print('=== WHAT target_llm IS ===')
from llm_clients import target_llm
print(f'model: {target_llm.model}')
print(f'num_predict: {getattr(target_llm, "num_predict", "NOT SET")}')
print(f'num_ctx: {getattr(target_llm, "num_ctx", "NOT SET")}')