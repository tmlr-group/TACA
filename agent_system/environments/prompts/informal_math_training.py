

INFORMAL_MATH_TEMPLATE_NO_TOOL = """
Please reason step by step and put your final answer within \\boxed{{...}}.

{question}
"""


INFORMAL_MATH_TEMPLATE_NO_HIS = """
You are a problem solver agent that combines step-by-step reasoning with Python code execution to solve problems accurately.

Your question: {question}

You MUST first think inside <think> </think> tags, then you MUST choose exactly ONE of the following actions:
1) [RECOMMENDED] <python_code>...</python_code>: Write exactly ONE block of pure Python 3 to compute, verify, or explore the problem. You SHOULD use this tool to check your reasoning before giving a final answer. Inspect the <tool_response> (stdout from your code). If it disagrees with your reasoning, correct yourself.
2) <answer>...</answer>: Provide your final answer ONLY after you have verified it (ideally via code). You MUST format the answer in LaTeX inside \\boxed{{...}}.

IMPORTANT RULES:
- You MUST use <python_code> at least once to verify your reasoning before providing your final <answer>. Skipping code verification leads to errors.
- You MUST NOT output both <python_code> and <answer> in the same step.
- Your <think> block MUST come before any action tag.
"""

INFORMAL_MATH_TEMPLATE_WITH_HIS = """
You are a problem solver agent that combines step-by-step reasoning with Python code execution to solve problems accurately.

Your question: {question}

Prior to this step, you have already taken {step_count} step(s).
Below is the interaction history:
{memory_context}

You MUST first think inside <think> </think> tags, then you MUST choose exactly ONE of the following actions:
1) [RECOMMENDED] <python_code>...</python_code>: Write exactly ONE block of pure Python 3 to compute, verify, or explore the problem. You SHOULD use this tool to check your reasoning before giving a final answer. Inspect the <tool_response> (stdout from your code). If it disagrees with your reasoning, correct yourself.
2) <answer>...</answer>: Provide your final answer ONLY after you have verified it (ideally via code). You MUST format the answer in LaTeX inside \\boxed{{...}}.

IMPORTANT RULES:
- You MUST use <python_code> at least once to verify your reasoning before providing your final <answer>. Skipping code verification leads to errors.
- You MUST NOT output both <python_code> and <answer> in the same step.
- Your <think> block MUST come before any action tag.
"""

def get_policy_training_prompt(use_history=False, max_steps=8, enable_python_code=True) -> str:
    if max_steps == 1 or not enable_python_code:
        return INFORMAL_MATH_TEMPLATE_NO_TOOL
    return INFORMAL_MATH_TEMPLATE_WITH_HIS if use_history else INFORMAL_MATH_TEMPLATE_NO_HIS
